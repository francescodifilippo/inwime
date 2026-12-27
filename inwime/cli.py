"""The `inwime` command."""
import argparse
import json
import math
import os
import sys

from . import __version__, catalog, doctor, installer, parallel, registry, server, storage


def build_parser():
    parser = argparse.ArgumentParser(prog='inwime', description='InWiMe: out-of-core local inference.')
    parser.add_argument('--version', action='version', version='inwime '+__version__)
    commands = parser.add_subparsers(dest='command', metavar='COMMAND')
    d = commands.add_parser('doctor', help='non-destructive audit of hardware, memory, storage and kernel')
    d.add_argument('--json', action='store_true', help='machine-readable report (schema inwime-doctor/1)')
    d.add_argument('--path', action='append', default=None, metavar='DIR',
                   help='storage location to assess (repeatable; default: Hugging Face hub cache)')
    d.add_argument('--host-margin-gib', type=float, default=storage.DEFAULT_MARGIN_BYTES/storage.GIB,
                   help='free space that must remain on the physical volume (default: 30)')
    d.add_argument('--no-host-query', action='store_true',
                   help='under WSL, do not query the Windows host through PowerShell')
    d.add_argument('--show-paths', action='store_true', help='do not redact user names in paths')

    m = commands.add_parser('models', help='Hugging Face catalog and local models: search, inspect, install, '
                            'import, list, use')
    models = m.add_subparsers(dest='models_command', metavar='MODELS_COMMAND')
    i = models.add_parser('info', help='describe one repository at one revision (no weights downloaded)')
    i.add_argument('spec', metavar='REPO[@REVISION]', help='e.g. Qwen/Qwen2.5-7B-Instruct@<full sha>')
    i.add_argument('--json', action='store_true', help='machine-readable output (schema inwime-model-info/1)')
    s = models.add_parser('search', help='search the whole Hugging Face catalog (no whitelist)')
    s.add_argument('text', nargs='?', help='text contained in the repository id')
    s.add_argument('--author', help='user or organization')
    s.add_argument('--task', help='pipeline tag, e.g. text-generation')
    s.add_argument('--family', help='architecture family tag, e.g. qwen2, llama')
    s.add_argument('--license', dest='licence', help='licence id, e.g. apache-2.0')
    s.add_argument('--min-params', help='minimum parameter count, e.g. 500M, 7B')
    s.add_argument('--max-params', help='maximum parameter count, e.g. 14B')
    s.add_argument('--sort', choices=tuple(catalog.SORTS),
                   default='downloads', help='popularity or date order, descending (default: downloads)')
    s.add_argument('--limit', type=int, default=20,
                   help='results per page, 1-%d (default: 20)' % catalog.MAX_PAGE_SIZE)
    s.add_argument('--page', type=int, default=1, help='page number, from 1')
    s.add_argument('--json', action='store_true', help='machine-readable output (schema inwime-model-search/1)')
    n = models.add_parser('install', help='download one Checkpoint into the Hugging Face cache, after a summary '
                          'and an explicit confirmation; every file is verified')
    n.add_argument('spec', metavar='REPO[@REVISION]', help='branch, tag or full SHA (default: main), resolved '
                   'to the full SHA before confirmation')
    n.add_argument('--yes', action='store_true', help='confirm without asking; accepted only with a full '
                   '40-hex SHA revision')
    n.add_argument('--host-margin-gib', type=float, default=storage.DEFAULT_MARGIN_BYTES/storage.GIB,
                   help='free space that must remain on the physical volume after the download (default: 30)')
    o = models.add_parser('import', help='register a local Checkpoint directory by reference (no copy, no change)')
    o.add_argument('path', metavar='PATH', help='directory with config.json, tokenizer and safetensors weights')
    li = models.add_parser('list', help='installed and imported models, their state, support and space')
    li.add_argument('--json', action='store_true', help='machine-readable output (schema inwime-model-list/1)')
    u = models.add_parser('use', help='choose the active model among the installed and imported ones')
    u.add_argument('name', metavar='ID', help='REPO@SHA or import path as shown by `inwime models list`; '
                   'REPO alone if one revision is installed')
    v = commands.add_parser('serve', help='OpenAI-compatible HTTP API over the active model (loopback only by '
                            'default, bearer API key required)')
    v.add_argument('--iris', action='store_true',
                   help='enable local telemetry and print a private read-only dashboard link (loopback only)')
    v.add_argument('--host', default=server.DEFAULT_HOST,
                   help='address to listen on (default: %s); a non-loopback address also needs '
                   '--allow-non-loopback' % server.DEFAULT_HOST)
    v.add_argument('--port', type=int, default=server.DEFAULT_PORT,
                   help='TCP port (default: %d; 0 picks a free one)' % server.DEFAULT_PORT)
    v.add_argument('--allow-non-loopback', action='store_true',
                   help='explicitly accept a --host that other machines may reach')
    v.add_argument('--keepalive-seconds', type=float, default=server.DEFAULT_KEEPALIVE_SECONDS,
                   help='interval of the SSE `: keepalive` comments sent while a streamed request has no '
                   'new model output (default: %g)' % server.DEFAULT_KEEPALIVE_SECONDS)
    v.add_argument('--queue-size', type=int, default=server.DEFAULT_QUEUE_SIZE,
                   help='requests that may wait behind the one in progress, in arrival order; more get '
                   'HTTP 429 (default: %d)' % server.DEFAULT_QUEUE_SIZE)
    v.add_argument('--max-request-seconds', type=float, default=None,
                   help='cancel a request this many seconds after its arrival, waiting included, and '
                   'answer HTTP 503 request_timeout (default: no limit)')
    v.add_argument('--shutdown-grace-seconds', type=float, default=server.DEFAULT_SHUTDOWN_GRACE_SECONDS,
                   help='at SIGINT or SIGTERM, time left to the inference in progress before it is '
                   'cancelled; waiting requests get HTTP 503 shutting_down at once (default: %g)'
                   % server.DEFAULT_SHUTDOWN_GRACE_SECONDS)
    v.add_argument('--max-context', type=int, default=None, metavar='TOKENS',
                   help='upper limit of the context capacity; the capacity plan may lower it to what the '
                   'memory allows (default: 16384 for the certified Qwen2.5-0.5B-Instruct, 8192 for '
                   'Qwen2.5-7B-Instruct, else the model context)')
    v.add_argument('--threads', type=int, default=None, metavar='N',
                   help='threads of the row-parallel kernels of the Percorso additivo (default: the usable '
                        'CPUs, at most %d); the results are the same bits for every N' % parallel.MAX_DEFAULT_THREADS)
    v.add_argument('--no-prefix-cache', action='store_true',
                   help='never reuse the prefix KV of a previous request (default: one slot, reused only '
                   'under the same API key and only for exactly matching tokens)')
    v.add_argument('--memory-reserve-mib', type=float, default=server.DEFAULT_RESERVE_BYTES/2**20,
                   help='application memory the capacity plan leaves to transient allocations '
                   '(default: %g)' % (server.DEFAULT_RESERVE_BYTES/2**20))
    return parser


def serve_main(parser, args):
    if not 0 <= args.port <= 65535:
        parser.error('--port must be between 0 and 65535')
    if not 0 < args.keepalive_seconds <= 3600:
        parser.error('--keepalive-seconds must be greater than 0 and at most 3600')
    if args.queue_size < 0:
        parser.error('--queue-size must not be negative')
    if args.max_request_seconds is not None and not 0 < args.max_request_seconds < math.inf:
        parser.error('--max-request-seconds must be a positive number of seconds')
    if not 0 <= args.shutdown_grace_seconds < math.inf:
        parser.error('--shutdown-grace-seconds must be a non-negative number of seconds')
    if args.max_context is not None and args.max_context < 1:
        parser.error('--max-context must be a positive number of tokens')
    if args.threads is not None and args.threads < 1:
        parser.error('--threads must be a positive number of threads')
    if not 0 <= args.memory_reserve_mib < math.inf:
        parser.error('--memory-reserve-mib must be a non-negative number')
    try:
        return server.serve(args.host, args.port, args.allow_non_loopback,
                            keepalive_seconds=args.keepalive_seconds, queue_size=args.queue_size,
                            max_request_seconds=args.max_request_seconds,
                            shutdown_grace_seconds=args.shutdown_grace_seconds,
                            max_context=args.max_context,
                            reserve_bytes=int(args.memory_reserve_mib*2**20),
                            prefix_cache=not args.no_prefix_cache, threads=args.threads, iris=args.iris)
    except server.ServeError as error:
        sys.stderr.write('inwime: %s\n' % catalog.printable(error))
        return error.exit_status
    except KeyboardInterrupt:
        return 130


def models_main(parser, args):
    if args.models_command is None:
        parser.parse_args(['models', '--help'])
    try:
        if args.models_command == 'install':
            if args.host_margin_gib < 0:
                parser.error('--host-margin-gib must not be negative')
            installer.install(args.spec, margin_bytes=int(args.host_margin_gib*storage.GIB), yes=args.yes)
            return 0
        if args.models_command == 'import':
            record = registry.import_checkpoint(args.path)
            sys.stdout.write(catalog.printable('imported by reference, nothing copied: %s (%d files, %d bytes)'
                                               % (record['path'], len(record['files']), record['bytes']))
                             + '\n  use it with: inwime models use %s\n' % catalog.printable(record['path']))
            return 0
        if args.models_command == 'use':
            entry = registry.use(args.name)
            sys.stdout.write(catalog.printable('active model: %s (%s, %s)' % (entry['id'], entry['source'],
                                                                            entry['state'])) + '\n')
            return 0
        if args.models_command == 'list':
            result = registry.inventory()
            if args.json:
                json.dump(result, sys.stdout, indent=1)
                sys.stdout.write('\n')
            else:
                sys.stdout.write(registry.render_list(result))
            return 0
        if args.models_command == 'info':
            result = catalog.info(args.spec)
        else:
            result = catalog.search(args.text, author=args.author, task=args.task, family=args.family,
                                    licence=args.licence, min_params=args.min_params,
                                    max_params=args.max_params, sort=args.sort, limit=args.limit,
                                    page=args.page)
    except catalog.CatalogError as error:
        sys.stderr.write('inwime: %s\n' % catalog.printable(error))
        return error.exit_status
    except KeyboardInterrupt:
        sys.stderr.write('inwime: interrupted\n')
        return 130
    if args.json:
        json.dump(result, sys.stdout, indent=1)
        sys.stdout.write('\n')
    else:
        render = catalog.render_info if args.models_command == 'info' else catalog.render_search
        sys.stdout.write(render(result))
    return 0


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == 'models':
        return models_main(parser, args)
    if args.command == 'serve':
        return serve_main(parser, args)
    if args.command != 'doctor':
        parser.print_help()
        return 2
    if args.host_margin_gib < 0:
        parser.error('--host-margin-gib must not be negative')
    result = doctor.report(paths=args.path, host_query=not args.no_host_query,
                           margin_bytes=int(args.host_margin_gib*storage.GIB))
    if not args.show_paths:
        result = doctor.redact(result, home=os.path.expanduser('~'))
    if args.json:
        json.dump(result, sys.stdout, indent=1)
        sys.stdout.write('\n')
    else:
        sys.stdout.write(doctor.render(result))
    return 1 if result['status'] == 'fail' else 0
