# Gate di #47 — Cache del prefisso KV per Contesto autorizzato

Stato: **PASS**. Sulla fixture, in CI, il riuso dello slot è bit-identico al prefill da zero (logits
dell'ultima posizione e intera KV pubblicata), anche dopo una divergenza, e key diverse non
condividono mai la KV. Sul Checkpoint reale, in locale, lo stesso vale per sei richieste consecutive,
e una chat di tre turni dà gli stessi token con e senza cache.
Checkpoint reale: `Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775`
(installato in #38, nessun nuovo download). Base: `main` a `f2c3d8f`. Date: 28 novembre e 1 dicembre
2026.

Gate **locale** per il Checkpoint reale: le misure vengono da un solo host e non si estendono ad
altre CPU, compilatori, librerie matematiche o numeri di thread. La CI ripete le attestazioni su
fixture.

## Che cosa è cambiato

- `inwime/prefix_cache.py`: `PrefixSlot`, la cache con un solo slot. Tiene una sessione del Percorso
  additivo tra le richieste, con la chiave di compatibilità di ciò che contiene.
  - Con la stessa chiave, `extend_to` tiene le posizioni pubblicate che coincidono esattamente con i
    token della richiesta, escluso l'ultimo token (servono i suoi logits). Il troncamento del resto è
    pubblicato prima di scrivere (#42).
  - Con un'altra chiave il contenuto viene espulso (`truncate(0)`, pubblicato prima di scrivere): la
    memoria resta, il contenuto no. Vale anche se la richiesta nuova poi fallisce.
  - `release` chiude la sessione e libera la memoria. L'invalidazione è il troncamento pubblicato:
    al prefisso comune quando il prefisso diverge, a 0 quando cambia la chiave.
- `inwime/engine.py`: sul Percorso additivo, salvo `--no-prefix-cache`, lo slot apre la sessione alla
  capacità pianificata alla prima richiesta e la conserva. La chiave comprende:
  - Checkpoint (identità, Revisione, file con dimensione e SHA256, firme verificate all'avvio);
  - tokenizer e configurazione (digest dei file);
  - rendering del prompt: `tokenizer` per `/v1/completions`, digest del chat template per la chat;
  - Percorso computazionale, kernel, operatori, tile;
  - parametri della KV (l'arena del piano: numero di elementi e tipo, FP64);
  - Contesto autorizzato della richiesta.

  Le posizioni sono sempre contigue da 0, quindi i token pubblicati le determinano. A ogni richiesta
  il Motore ricontrolla dispositivo, inode, dimensione e date sia dei file aperti dalla sessione sia
  dei loro percorsi; se qualcosa è cambiato, libera lo slot e risponde 500 `checkpoint_changed` fino
  al riavvio. Lo slot si libera anche all'arresto, sul worker che possiede la sessione, e prima di
  una richiesta senza Contesto autorizzato (solo chiamate in processo, mai via HTTP), la cui sessione
  non deve stare accanto allo slot. Il Percorso congelato non riusa mai.
- `inwime/server.py`: ogni riga non vuota del file della API key è una key, e ogni key un Contesto
  autorizzato. Il Motore riceve il digest SHA-256 della key, mai la key. Tutte le key vengono
  confrontate a ogni richiesta, quindi il tempo non rivela quale ha coinciso. Una riga non valida
  blocca l'avvio con il suo numero, mai con il contenuto.
- `inwime/capacity.py`: lo slot è la sessione stessa, quindi non aggiunge byte al piano e non cambia
  la capacità. Il piano lo riporta come memoria trattenuta tra le richieste (`slot_bytes`,
  `prefix_cache.retained_bytes`), e il banner stampa `prefix cache: 1 slot, retains N bytes`.
- Diagnostica: `inwime.prefix_cache` riporta `enabled` e `reused_tokens`.

Decisioni del proprietario del 28 novembre 2026: file di key multi-riga; slot alla capacità piena del
piano, perché i turni dell'harness crescono e uno slot dimensionato sulla richiesta non verrebbe quasi
mai riusato.

## Attestazione 1 — Slot, bit-identità con il prefill da zero (fixture, CI)

`tests_inwime/test_prefix_cache.py`, fixture M10 non tied, riferimento Python e kernel nativi. Il
riferimento di ogni chiamata è una sessione nuova che fa il prefill dei token finali dalla posizione
0: si confrontano i byte dei logits dell'ultima posizione e dell'intera KV pubblicata.

- Stessa key: primo turno (0 posizioni riusate), turno successivo (6), prefisso divergente (3); la
  traccia mostra che si calcolano solo le posizioni oltre il prefisso tenuto.
- Key diversa con gli stessi token: 0 riusate, tutte le posizioni ricalcolate; tornando alla prima key
  il suo contenuto è stato espulso (0 riusate).
- Una richiesta con un'altra key cancellata prima di iniziare espelle comunque il contenuto.
- Memoria trattenuta pari al piano della sessione (almeno la KV FP64 di tutte le posizioni) fino a
  `release`; un'espulsione tiene la memoria e la sessione.

## Attestazione 2 — Motore via HTTP (fixture, CI)

`tests_inwime/test_serve.py`, `tests_inwime/test_queue.py`:

- turni con la stessa key: `reused_tokens` 0, 4, 2, con i token del greedy del Percorso congelato;
- key diverse dal file multi-riga: nessun riuso tra loro, espulsione reciproca;
- `--no-prefix-cache` e `INWIME_COMPUTE_PATH=frozen`: `enabled: false`, nessun riuso, banner
  `prefix cache: off`;
- un file cambiato sotto lo slot trattenuto: 500 `checkpoint_changed` alla richiesta e alle
  successive;
- banner: la memoria trattenuta è il piano della sessione alla capacità;
- il retry identico dopo una cancellazione in decode riusa le 4 posizioni pubblicate dal calcolo
  abbandonato, esclusa l'ultima (`prefill 11`); all'arresto il worker chiude lo slot.

## Attestazione 3 — Slot sul Checkpoint reale (locale)

`tools/prefix47_gate.py slot` → [`slot.json`](slot.json). Sessioni costruite come le costruisce il
Motore (capacità 512, blocco 32, kernel e operatori nativi passati al gate). Ogni chiamata è
confrontata byte per byte con una sessione nuova che fa il prefill degli stessi token.

| Richiesta | Contesto | Token | Riusati | Secondi | Bit-identica |
|---|---|---:|---:|---:|---|
| primo turno, slot vuoto | A | 96 | 0 | 54,7 | sì |
| turno successivo, estensione esatta | A | 136 | 96 | 16,2 | sì |
| turno divergente | A | 100 | 60 | 14,9 | sì |
| stessi token, altro Contesto autorizzato | B | 100 | 0 | 32,6 | sì |
| di nuovo A, dopo l'espulsione | A | 100 | 0 | 20,5 | sì |
| A, stessi token di nuovo | A | 100 | 99 | 1,2 | sì |

Memoria: lo slot trattiene 33.787.275 B secondo il piano; la RSS cresce di 30.208.000 B quando la
sessione è costruita (arene azzerate, quindi residenti). Picco RSS del processo: 239.768 KiB, comprese
le sessioni di confronto. Letture: 13.087.013.120 B di pesi letti dallo slot; 20.963.733.504 B letti
dai dispositivi dall'intero processo, comprese la verifica SHA256 all'avvio e le sessioni di
confronto: la page cache non ha servito le riletture. I secondi non sono una misura di prestazioni:
il carico medio prima del run era alto (15,9 su 1 minuto) per una suite di test appena conclusa, e
temperatura e alimentazione non sono misurate.

## Attestazione 4 — Chat di tre turni, parità dei token (locale)

`tools/prefix47_gate.py turns` → [`turns.json`](turns.json). Il Motore serve tre turni di chat
renderizzati dal chat template del Checkpoint, con `prepare_chat` e `generate` come li chiama lo
strato HTTP, greedy con `repetition_penalty` 1, 24 token al massimo, sotto un solo Contesto
autorizzato; poi, nello stesso processo, gli stessi turni con la cache disattivata. Carico medio
prima del run: 1,26.

| Turno | Token del prompt | Riusati (cache) | Secondi (cache) | Secondi (senza) | Token generati |
|---|---:|---:|---:|---:|---:|
| 1 | 47 | 0 | 36,4 | 26,9 | 24 |
| 2 | 100 | 70 | 24,4 | 36,6 | 24 |
| 3 | 146 | 123 | 18,7 | 40,9 | 19 |

Parità dei token: identici in tutti e tre i turni. Capacità pianificata 16.384 token; con la cache lo
slot trattiene 814.054.795 B (la sessione alla capacità), senza cache 0. Picco RSS del processo, che
ha ospitato i due Motori uno dopo l'altro: 993.848 KiB.

Letture: ogni Motore verifica lo SHA256 dei pesi all'avvio (988.097.824 B). Dai dispositivi il
processo ha letto 1.078.181.888 B durante il run con la cache, il primo (letture a freddo), e
6.062.080 B durante quello senza cache, servito dalla page cache. I secondi comprendono i decode,
che rileggono tutti i pesi a ogni token e dominano il tempo; il primo turno, che in entrambi i run
non riusa nulla, è più lento nel run a freddo (36,4 contro 26,9 s). La differenza di tempo non è
quindi attribuibile solo al riuso e non va letta come speedup: l'attestazione è la parità dei token
con le posizioni riusate. Temperatura e alimentazione non sono misurate. Un run precedente, prima
dell'aggiunta delle letture al report, aveva dato gli stessi token e le stesse posizioni riusate.

## Limiti

- Uno slot solo: due conversazioni alternate con la stessa key si espellono a vicenda il prefisso non
  comune; una key diversa espelle sempre.
- Con la cache attiva lo slot trattiene la sessione alla capacità per tutta la vita del server, anche
  dopo richieste brevi (814 MB per il 0.5B a 16.384 token). `--no-prefix-cache` torna alle sessioni
  per richiesta.
- La chiave di compatibilità è calcolata una volta, a fine caricamento: i suoi elementi non cambiano
  durante la vita del processo, salvo i file dei pesi, ricontrollati a ogni richiesta.
- Il riuso si disattiva per l'intero server (`--no-prefix-cache`), non per singola key.
- Il controllo dei file a ogni richiesta ora confronta anche i percorsi, oltre ai file aperti, anche
  senza cache e sul Percorso congelato: è più stretto di prima, il calcolo del Percorso congelato non
  cambia.
- Il gate del Checkpoint reale è a un thread; il multithreading arriva con #43.

## Riproduzione

    make cpu-kernel ops-kernel
    PYTHONPATH=. .venv-product/bin/pytest -q tests_inwime
    export PYTHONPATH=. INWIME_CPU_KERNEL=build/libinwime_cpu.so INWIME_OPS_KERNEL=build/libinwime_ops.so
    .venv-product/bin/python -m tools.prefix47_gate slot --output results/issue47/slot.json
    .venv-product/bin/python -m tools.prefix47_gate turns --output results/issue47/turns.json
