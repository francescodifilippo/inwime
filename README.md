> **InWiMe — missione:** rendere progressivamente eseguibile **qualsiasi modello di qualsiasi dimensione con le risorse hardware disponibili**, nei limiti fisici minimi necessari per ciascun checkpoint e host. CPU-first e 16 GiB sono il **banco di prova iniziale**, non vincoli del prodotto. [Visione, criteri di fattibilità, prove concluse e roadmap](docs/VISION_AND_ROADMAP.md). La documentazione storica dei benchmark qui sotto non rappresenta da sola lo stato attuale: gli incrementi 7–10 hanno eseguito LLM pubblici addestrati, fino a Qwen2.5-14B BF16 con pesi attivi oltre la RAM fisica host (incremento 10, gate A–H PASS). La prossima tappa è la release v0.1.0-alpha ([#26](https://github.com/francescodifilippo/inwime/issues/26)).

## Installazione del pacchetto `inwime` (in sviluppo, v0.1.0-alpha)

Linux x86-64 o WSL2, Python ≥3.11. Si installa in un ambiente utente, senza privilegi di sistema:

```sh
python3 -m venv ~/.venvs/inwime && ~/.venvs/inwime/bin/pip install .   # oppure: pipx install .
~/.venvs/inwime/bin/inwime doctor          # audit non distruttivo; --json per il report versionato
```

Con un compilatore C l'installazione include due librerie native: il kernel FP64 di M10, compilato senza modifiche, e gli operatori del Percorso additivo (`native/inwime_ops.c`, [#41](https://github.com/francescodifilippo/inwime/issues/41)). Senza compilatore resta il fallback Python, molto più lento. `inwime doctor` mostra:
- CPU e memoria applicativa, con i limiti cgroup v2;
- sotto WSL2, la RAM fisica dell'host e lo spazio fisico del volume che contiene il VHDX;
- lo spazio utilizzabile al netto di un margine di 30 GiB (`--host-margin-gib`);
- l'esito del self-test bit per bit del kernel e del gate degli operatori: ogni operatore nativo che non dà gli stessi bit del riferimento Python su questo host è sostituito dal riferimento (`INWIME_OPS_KERNEL=off` li disattiva tutti).

I dati non rilevabili compaiono come `unknown`. I nomi utente nei percorsi sono oscurati per default (`--show-paths` li mostra).

### Catalogo Hugging Face

```sh
inwime models search qwen --family qwen2 --license apache-2.0 --max-params 8B --sort downloads --page 2
inwime models info Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28   # --json: inwime-model-info/1
```

`search` interroga l'intero catalogo, senza whitelist, con filtri per testo, autore, task, famiglia, licenza e dimensione. La dimensione è il numero di parametri dichiarato dal Hub (`--min-params`, `--max-params`), non i byte. Ordina per popolarità o data e restituisce una pagina alla volta (`--limit`, `--page`). I Checkpoint da certificare nella v0.1 (`*`) e i repository con una Revisione verificata (`v`) sono evidenziati, ma la scelta resta libera.

`info` non scarica pesi e non scrive nella cache. Risolve la Revisione nello SHA completo e legge config, tokenizer, chat template, indice e header safetensors (byte range). Mostra:
- architettura e `model_type`;
- dtype nativo e dichiarato, sharding;
- dimensione dei pesi presa da siblings e LFS;
- contesto, licenza, stato gated;
- chat template e template con tool.

Poi mostra gli Stati di capacità e la Vista di supporto:
- `supported`: `numerically_verified` raggiunto, solo per le Revisioni verificate in M7–M10;
- `partial`: un adapter InWiMe risolve il grafo, ma il Checkpoint non è verificato;
- `unknown`: tutti gli altri casi, sia quando il supporto non è determinabile sia quando manca qualcosa di noto. La diagnosi dice cosa.

La diagnosi elenca tutto ciò che manca, non solo il primo stato fallito. Per esempio `Qwen/Qwen2.5-0.5B-Instruct` oggi risulta `unknown`: ha la testa legata (`tie_word_embeddings=true`) e l'adapter Qwen2 la supporterà solo con il ticket del Motore.

La diagnosi copre architettura, operatori, dtype, tokenizer e `trust_remote_code` (non supportato nella v0.1). `resource_plan_feasible` dipende dall'host e il catalogo non lo valuta.

Autenticazione: solo quella standard di `huggingface_hub` (`hf auth login`, `HF_TOKEN`). L'endpoint segue `HF_ENDPOINT`. Codici di uscita:
- 3: repository o revisione inesistente;
- 4: modello gated senza autenticazione;
- 5: licenza gated non accettata;
- 6: rate limit (HTTP 429) ancora attivo dopo i tentativi. `info` ritenta fino a 3 volte, rispettando l'attesa annunciata se non supera 60 s. `search` usa i tentativi di `huggingface_hub`;
- 7: Hub irraggiungibile o `HF_HUB_OFFLINE`;
- 8: un file di metadati supera il limite di 16 MiB (non viene scaricato).

Con la telemetria attiva, `huggingface_hub` salva in `HF_HOME` il proprio registro degli agent harness. `HF_HUB_DISABLE_TELEMETRY=1` lo evita.

### Installazione e gestione dei modelli

```sh
inwime models install Qwen/Qwen2.5-0.5B-Instruct            # riepilogo, poi chiede conferma
inwime models install Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775 --yes
inwime models import ~/checkpoints/SmolLM2-135M              # riferimento, nessuna copia
inwime models list                                           # --json: inwime-model-list/1
inwime models use Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775
```

`install` non scarica nulla senza conferma esplicita. Prima della conferma mostra un riepilogo:
- repository e Revisione risolta nello SHA completo (anche se si chiede un branch o un tag);
- numero di file, dimensione esatta, byte ancora da scaricare e file già presenti nella cache;
- duplicati: blob identici già presenti nella cache sotto un altro repository;
- destinazione nella cache Hugging Face standard (`HF_HUB_CACHE`, `HF_HOME`), condivisa con gli altri strumenti;
- backing e spazio fisico libero del volume (sotto WSL2, il volume Windows che contiene il VHDX), con lo spazio che resterebbe dopo il download.

`--yes` conferma senza chiedere, ma solo con la Revisione scritta come SHA completo di 40 caratteri, già nota all'utente.

Il download è rifiutato se sul volume fisico resterebbero meno di 30 GiB liberi (`--host-margin-gib`) o se lo spazio fisico non è determinabile (fail-closed). Lo spazio viene misurato di nuovo dopo la conferma e prima di ogni file. RAM e paging non fermano mai un'acquisizione (policy #25).

Ogni file viene verificato dopo il download:
- i file LFS (pesi) con lo SHA256 dichiarato dal Hub;
- gli altri file con dimensione e git blob id.

Un file che non supera la verifica rende l'installazione `failed`. Se l'ha scaricato questa installazione, il file viene rimosso dalla cache. Se invece era già nella cache, scaricato da un altro strumento, resta dov'è: il messaggio indica il percorso da rimuovere prima di riprovare. Ogni file verificato diventa di sola lettura, anche se l'installazione poi fallisce. I pesi non vengono mai convertiti né quantizzati. I file di pesi in formati che il loader safetensors non legge (`.bin`, `.gguf`, `.onnx`, ...) non vengono scaricati se il Checkpoint ha pesi safetensors.

Resume: un'installazione interrotta si riprende rilanciando lo stesso comando. I file già nella cache non vengono riscaricati, solo verificati di nuovo. Dentro un singolo file, `huggingface_hub` riprende un trasferimento interrotto con richieste a byte range, ma solo nello stesso processo: un file lasciato a metà da un processo terminato riparte da zero. Una sola installazione alla volta: una seconda esce subito.

Il Registro dei modelli sta in `INWIME_HOME`, altrimenti in `$XDG_DATA_HOME/inwime` (default `~/.local/share/inwime`). Contiene:
- un manifest per ogni installazione (`installed/*.json`, schema `inwime-install-manifest/1`) con identità, endpoint, versione del client, Revisione ed esito della verifica di ogni file. Non contiene credenziali;
- i riferimenti ai Checkpoint importati (`imported/*.json`);
- il modello attivo (`active.json`).

`import` non copia e non modifica nulla. Registra il percorso con dimensione e data di modifica dei file, così `list` segnala un Checkpoint cambiato (`changed`) o sparito (`missing`). `list` legge solo file locali e mostra, per ogni Checkpoint, lo stato, lo spazio occupato e la Vista di supporto calcolata da config e header locali. Gli stati sono `verified`, `failed`, `incomplete`, `missing`, `imported` e `changed`. `verified` vuol dire che l'installazione ha verificato ogni file e che i file sono ancora presenti con la dimensione registrata: `list` e un nuovo `install` non ricalcolano gli hash. Non va confuso con lo Stato di capacità `numerically_verified`. `use` accetta solo Checkpoint `verified` o `imported`.

Codici di uscita aggiuntivi:
- 9: conferma non data;
- 10: spazio insufficiente o non determinabile;
- 11: un'altra installazione in corso;
- 12: verifica fallita;
- 13: modello non utilizzabile per `use`.

`doctor` e `list` non contattano mai il Hub e non scaricano nulla.

### Telemetria locale con Iris

Con un modello attivo, avvia `inwime serve --iris` e apri il link privato stampato nel terminale. Iris è facoltativo e richiede un indirizzo di loopback anche con `--allow-non-loopback`. Il link consente di leggere le metriche di tutti i contesti del processo. Custodisci anche i log del terminale. Per ricaricare la pagina riapri il link completo. La credenziale di lettura cambia a ogni avvio ed è separata dalla chiave API.

Il pannello interroga `GET /iris/data` ogni secondo. Mantiene in RAM 120 campioni del processo e le ultime 32 generazioni terminate. **Pausa** ferma gli aggiornamenti della pagina. **Esporta JSON** salva manualmente i dati visualizzati nello schema `inwime-iris/1`. Iris non invia dati a servizi esterni e omette testo, ID dei token, percorsi locali, credenziali e identificativi del modello. Il campo `prompt` è il numero di token in ingresso.

- **Primo token** misura il tempo dall'avvio della generazione sul worker alla prima scelta. La coda è separata. Il tempo percepito dal client comprende anche preparazione e rete.
- **Decodifica** divide i token dopo il primo per il tempo fra prima e ultima scelta. Un solo token dà un valore indeterminato. Il grafico Token include i periodi di inattività.
- **CPU** misura i core equivalenti usati dal processo. **RSS** e picco provengono da `/proc/self/status`. Le dimensioni della sessione e della KV sono stime del piano di memoria.
- **Disco** misura la variazione di `read_bytes` in `/proc/self/io` per secondo. Le letture dalla cache possono dare zero. I byte dei pesi richiesti e letti dal backend sono contatori separati. La verifica iniziale di integrità ha un proprio contatore.
- **Tempi del motore** separa la sovrapposizione fra calcolo e lettura. Attesa ed espansione possono sovrapporsi ad altre attività e sono riportate a parte. I totali riguardano le generazioni avviate sul worker. I rifiuti HTTP e le cancellazioni prima dell'esecuzione sono esclusi.

Questa versione osserva un processo CPU su Linux o WSL2. Un trattino indica un dato assente. [Licenze dei componenti e criteri per il riuso](docs/LICENZE_RIUSO.md).

### API HTTP (`inwime serve`)

```sh
inwime serve                       # http://127.0.0.1:8642, modello attivo scelto con `models use`
KEY=$(cat "${INWIME_HOME:-$HOME/.local/share/inwime}/server/api-key")
curl -s http://127.0.0.1:8642/v1/models -H "Authorization: Bearer $KEY"
curl -s http://127.0.0.1:8642/v1/completions -H "Authorization: Bearer $KEY" \
     -H 'Content-Type: application/json' \
     -d '{"model": "<id del modello attivo>", "prompt": "Il cielo è", "max_tokens": 8}'
curl -sN http://127.0.0.1:8642/v1/chat/completions -H "Authorization: Bearer $KEY" \
     -H 'Content-Type: application/json' \
     -d '{"model": "<id>", "messages": [{"role": "user", "content": "Ciao"}], "stream": true}'
```

Il server espone un'API compatibile con OpenAI, servita dal Motore. Ogni processo ha un solo Coordinatore. Il Coordinatore possiede il modello attivo e l'unico worker che calcola. Le richieste vengono eseguite una alla volta, in ordine di arrivo, fuori dall'event loop HTTP.
- **Rete:** il server ascolta solo su loopback. Un indirizzo diverso richiede `--host` insieme a `--allow-non-loopback`.
- **API key:** è obbligatoria come bearer. Il primo avvio la genera in `<Registro dei modelli>/server/api-key`, con permessi 0600. Il server non la stampa e non la registra. Il server non parte se il file è accessibile ad altri utenti. I log di accesso sono disattivati.
  - Ogni riga non vuota del file è una key a sé, e ogni key è un Contesto autorizzato distinto: per esempio una key per profilo dell'harness. Il banner riporta solo quante sono. Per aggiungerne una: `printf 'inwime-%s\n' "$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')" >> <file>`, poi riavviare il server.
  - Una riga non valida (meno di 32 caratteri, spazi o caratteri non ASCII stampabili) blocca l'avvio con il numero della riga, mai con il suo contenuto.
- **`GET /v1/models`:** restituisce il modello attivo.
- **`POST /v1/chat/completions`:** il prompt è renderizzato con il chat template del Checkpoint da `AutoTokenizer.apply_chat_template()` di Transformers 5.24.0, sempre con `trust_remote_code=False`. Testo e token ID sono quelli di Transformers, inclusi ruoli `system`, `user`, `assistant` e `tool`, `tools` e `add_generation_prompt`. Le parti di contenuto di tipo testo vengono unite in una stringa. Un Checkpoint senza chat template riceve 400 `chat_template_unavailable` sulla chat; `/v1/completions` resta disponibile. Il limite di token è `max_tokens` o `max_completion_tokens`. Se mancano entrambi vale 512, o il resto della capacità di contesto se è minore: con `--no-prefix-cache` una sessione riserva la KV FP64 per prompt + limite, quindi un limite fisso tiene economiche le chat brevi.
- **`POST /v1/completions`:** il prompt è tokenizzato con `tokenizer.json`, come nel Percorso congelato. Se mancano `max_tokens` e `max_completion_tokens`, il limite vale 16, come in OpenAI.
- **Streaming SSE (`"stream": true`):** header e un primo commento `: keepalive` partono prima che la richiesta raggiunga il worker. Finché non c'è testo nuovo del modello, segue un commento ogni 15 s (`--keepalive-seconds`). I commenti non contengono dati e non simulano progressi. `stream_options.include_usage` aggiunge un ultimo chunk con `usage` e `choices` vuoto. Lo stream termina con `data: [DONE]`. Un errore durante il calcolo arriva come evento `{"error": ...}`, seguito da `[DONE]`.
- **Campionamento:** `temperature`, `top_p`, `top_k`, `repetition_penalty`, `seed` e `stop` seguono questa precedenza:
  1. il valore del client;
  2. `generation_config.json` del Checkpoint;
  3. i default di `GenerationConfig` di Transformers (`temperature` 1.0, `top_p` 1.0, `top_k` 50, `repetition_penalty` 1.0).

  Come in Transformers, `generation_config.json` campiona solo con `do_sample: true`, e `do_sample` assente vale `false`. Senza `do_sample: true` e senza `temperature` del client la temperatura effettiva è quindi 0, cioè greedy. La `repetition_penalty` di `generation_config.json` vale anche in greedy, come in Transformers: Qwen2.5-Instruct dichiara 1.1, quindi un confronto con il greedy del Percorso congelato richiede `repetition_penalty` 1 dal client. `temperature` 0 è greedy: vince il logit più alto e, a parità, il token con l'ID più basso, come nel Percorso congelato. `top_k` 0 disattiva il filtro. Lo stesso `seed` dà gli stessi token sullo stesso Checkpoint, Percorso computazionale e piattaforma. Senza `seed`, il server ne sceglie uno casuale.
- **Stop ed EOS:** le stop sequence (al massimo 4) sono riconosciute anche quando attraversano più token. Il testo che potrebbe essere l'inizio di una stop sequence resta trattenuto, quindi lo stream non emette mai frammenti da sopprimere. Le stop sequence si cercano nel testo restituito, che non contiene i token speciali: una stop sequence come `<|im_end|>` non scatta mai, l'EOS sì. Ogni ID EOS di `generation_config.json` termina la generazione. L'EOS e il token che completa la stop sequence contano in `completion_tokens`, ma non producono testo.
- **Estensione diagnostica:** con `"inwime_diagnostics": true` la risposta, o l'ultimo chunk con `finish_reason`, contiene un oggetto `inwime`. L'oggetto riporta i token ID del prompt e della risposta, i parametri di campionamento effettivi con la loro origine (`client`, `generation_config`, `default`, `server`), il Percorso computazionale e `prefix_cache` (`enabled`, `reused_tokens`: le posizioni riusate dallo slot). Senza il campo, la risposta è OpenAI standard.
- **Parametri non supportati:** `n` diverso da 1, `logprobs`, `logit_bias`, `presence_penalty` e `frequency_penalty` diversi da 0 e `tool_choice` diverso da `auto` ricevono 400 `unsupported_parameter`.
- **Coda e cancellazione:** il calcolo gira nel worker del Coordinatore, mai nell'event loop. Keepalive e altre richieste continuano durante il calcolo. Una sola inferenza alla volta.
  - Fino a `--queue-size` richieste (default 4) attendono in ordine di arrivo. La successiva riceve 429 `queue_full`, prima di essere tokenizzata.
  - Il 429 non ha `Retry-After`: il server non ha una stima fondata di quando si libera un posto. I limiti di token delle richieste in coda danno solo un massimo.
  - Una richiesta viene ritirata quando il client si disconnette, quando scade `--max-request-seconds` dal suo arrivo o quando il server si ferma. Per default non c'è limite di tempo.
  - Allo scadere del limite la risposta è 503 `request_timeout`, attesa in coda e preparazione incluse. In streaming lo stesso errore arriva come evento, seguito da `[DONE]`.
  - Una richiesta in coda esce subito. Una richiesta in calcolo si ferma al successivo controllo di cancellazione del runtime, prima di ogni layer e di ogni lettura di pesi. Il runtime scarta la KV candidata, anche su errore: nessuno stato parziale viene pubblicato, e lo stato visibile resta l'ultimo pubblicato.
  - Il posto di una richiesta cancellata resta occupato finché il worker non ha finito con la sessione: chiusa, oppure restituita allo slot della cache del prefisso con il suo ultimo stato pubblicato. Un retry identico dell'harness dopo un suo timeout attende quindi la fine del calcolo abbandonato e non gira mai in parallelo. Con la stessa key, il retry riusa il prefisso pubblicato dal calcolo abbandonato.
  - All'arresto (SIGINT/Ctrl+C o SIGTERM) il server smette di ascoltare. Le richieste in coda e quelle nuove ricevono subito 503 `shutting_down`. L'inferenza in corso può finire entro `--shutdown-grace-seconds` (default 10). Allo scadere viene cancellata come sopra, sempre con 503 `shutting_down`, e il processo esce quando il worker ha chiuso la sessione. Un secondo Ctrl+C non aspetta più la risposta: l'inferenza viene cancellata subito e il processo aspetta il worker fino a 60 s.
- **Capacità di contesto ([#42](https://github.com/francescodifilippo/inwime/issues/42), ADR 0001):** all'avvio, caricato il modello, il server calcola il piano di capacità e stampa la riga `context capacity: N tokens, bound by memory|upper_limit|context`. La capacità è il massimo numero di token il cui piano di memoria della sessione (KV, attivazioni, accumulatori, workspace, metadati, logits, tile di pesi e staging, più la memoria che una cache trattiene oltre la sessione: lo slot della cache del prefisso è la sessione stessa e non aggiunge nulla) sta nella memoria applicativa disponibile, meno una riserva per le allocazioni transitorie (`--memory-reserve-mib`, default 256). La memoria applicativa disponibile è `MemAvailable` limitata dallo spazio libero sotto ogni limite cgroup v2. La capacità non supera mai `max_position_embeddings` né il limite superiore: `--max-context N`, altrimenti 16.384 token per `Qwen/Qwen2.5-0.5B-Instruct` e 8.192 per `Qwen/Qwen2.5-7B-Instruct` alle Revisioni certificate. Se la memoria applicativa non è misurabile, o non basta per un token, il server non parte (codice 13). Una richiesta con prompt + limite di token oltre la capacità riceve 400 `context_length_exceeded` prima di entrare in coda: come in OpenAI, prompt + limite non supera la capacità, anche se l'ultimo token generato non entra mai nella KV. Il piano è fatto una volta, all'avvio: la memoria usata in seguito da altri processi non lo aggiorna.
- **Cache del prefisso KV ([#47](https://github.com/francescodifilippo/inwime/issues/47), ADR 0001):** sul Percorso additivo il server tiene un solo slot: una sessione alla capacità pianificata, aperta alla prima richiesta e conservata tra le richieste. Il banner stampa `prefix cache: 1 slot, retains N bytes between requests`: è memoria trattenuta finché il server resta attivo, anche per richieste brevi.
  - Una richiesta riusa le posizioni pubblicate solo se la chiave di compatibilità coincide (Checkpoint e file verificati, tokenizer, rendering del prompt, configurazione, Percorso computazionale e operatori, parametri della KV, Contesto autorizzato) e solo per i token che coincidono esattamente con il prefisso pubblicato. L'ultimo token del prompt si ricalcola sempre, perché servono i suoi `logits`.
  - Se il prefisso diverge, il troncamento al prefisso comune è pubblicato prima di scrivere. Una richiesta con un'altra key espelle il contenuto dello slot: le key diverse non condividono mai la KV. La key non dice mai che due richieste sono la stessa conversazione: decide solo la corrispondenza esatta dei token.
  - Il risultato è bit-identico al prefill da zero, per `logits` e KV. Una cancellazione o un errore lasciano nello slot l'ultimo stato pubblicato.
  - `--no-prefix-cache` disattiva il riuso: ogni richiesta ha una sessione propria, dimensionata su prompt + limite di token e chiusa alla fine. Il Percorso congelato (`INWIME_COMPUTE_PATH=frozen`) non riusa mai. Il banner stampa allora `prefix cache: off`.
  - Lo slot si libera all'arresto del server, o quando un file del Checkpoint risulta cambiato.
- **Errori in stile OpenAI:** 400 (anche `context_length_exceeded`, prima di iniziare il calcolo), 401, 404 (`model_not_found`, endpoint sconosciuto), 405, 429 (`queue_full`), 500 e 503 (`request_timeout`; `shutting_down` mentre il server si ferma). Senza key valida ogni risposta è 401.
- **Integrità:** all'avvio il server calcola lo SHA256 di ogni file di pesi e stampa i byte letti. Ogni richiesta controlla che dispositivo, inode, dimensione e date coincidano con quelli verificati, sia per i file aperti sia per i loro percorsi: senza cache del prefisso riapre i file, con lo slot ricontrolla i file che la sessione tiene aperti. Se un file è cambiato, la richiesta riceve 500 `checkpoint_changed` fino al riavvio. Lo SHA256 non viene ricalcolato a ogni richiesta.

Limiti di questa versione:
- Il calcolo usa il Percorso additivo ([#41](https://github.com/francescodifilippo/inwime/issues/41), ADR 0001): prefill a blocchi di 32 posizioni, `logits` solo sull'ultima posizione, operatori nativi in C, un solo thread. È bit-identico al Percorso congelato sulle configurazioni certificate ([evidenze](results/issue41/README.md)). Il multithreading arriva con [#43](https://github.com/francescodifilippo/inwime/issues/43). `INWIME_COMPUTE_PATH=frozen` riporta il server al Percorso congelato (rollback dell'ADR 0001).
- Il server accetta solo Checkpoint Qwen2, con testa tied o non tied, e con `tokenizer.json`.
- Un Checkpoint installato con `models install` viene servito dalla cache Hugging Face senza scriverci nulla. All'avvio il server controlla che ogni file di pesi punti al blob verificato dall'installazione. Un Checkpoint importato con `models import` deve invece avere il descrittore del runtime (`safetensors.json`).
- La KV ha un solo banco, senza copie ([#42](https://github.com/francescodifilippo/inwime/issues/42), [evidenze](results/issue42/README.md)): il commit pubblica la nuova lunghezza; se il prefisso diverge, il troncamento è pubblicato prima di scrivere e solo il resto viene calcolato. Tra richieste la KV si riusa dallo slot della cache del prefisso ([#47](https://github.com/francescodifilippo/inwime/issues/47)), che ha una sola sessione: due conversazioni alternate con la stessa key si espellono a vicenda il prefisso non comune. La memoria temporanea dipende solo dal blocco.
- Una richiesta cancellata si ferma al successivo controllo: prima di ogni lettura di pesi, di ogni layer e di ogni operatore, e dentro gli operatori nativi `linear` (a ogni segmento di riga di una tile) e `attention` (a ogni coppia posizione, head). Gli altri operatori, lineari nel blocco, non si interrompono a metà.
- Le chiamate `<tool_call>` del modello restano testo; la loro conversione in `tool_calls` OpenAI arriva con [#44](https://github.com/francescodifilippo/inwime/issues/44).

Codici di uscita di `serve`:
- 1: altri errori di avvio (file della key, porta occupata);
- 2: indirizzo non loopback senza `--allow-non-loopback`, opzioni non valide (per esempio `--queue-size` negativo);
- 3: nessun modello attivo;
- 13: modello attivo non servibile, anche quando il piano di capacità non è fattibile.

# Benchmark BF16 con streaming esplicito

**Fonti e antecedenti del progetto:** [related work e attribuzioni](docs/RELATED_WORK.md) · [catalogo storico completo F01–F62](docs/INWIME_TECHNIQUE_WATCHLIST.md).

Benchmark C++17, CUDA Runtime e cuBLAS per `C_block = A_block × B`.
`A` è un file sintetico BF16 letto un blocco alla volta; `B` è BF16 residente;
accumulo e output sono FP32. Non richiede modelli, download o configurazioni di sistema.
La CPU decodifica BF16 in FP32 e usa OpenMP/SIMD: è una baseline implementata nel
progetto, non un confronto con una libreria BLAS CPU ottimizzata.

## Compilazione e verifica

Richiede CUDA Toolkit con header e librerie nel percorso del compilatore,
GCC 13, OpenMP e Linux con `O_DIRECT`. Non contiene kernel personalizzati:
il codice CUDA invoca `cublasGemmEx`, quindi si compila con il compilatore C++.

```bash
make
make test
# Richiede GPU Ampere o successiva realmente accessibile:
LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" python3 tests/smoke.py --gpu
```

Il test confronta tutti gli output con un riferimento FP64 indipendente,
inclusi un solo blocco, numero dispari di blocchi, riuso dei due buffer e dimensioni
non multiple delle tile. Verifica anche corruzione, troncamento e parametri errati.
Le esecuzioni normali controllano fino a 32 elementi per blocco; `--full-check`
controlla ogni elemento. Gli input sono valori BF16 esatti, variabili per blocco,
con segni misti; la conversione non introduce arrotondamento né quantizzazione.
La validazione avviene fuori dalla misura e fallisce con exit code 1.

## Esecuzione

```bash
mkdir -p data results
# 640 blocchi da 8 MiB = 5 GiB, superiori alla VRAM della RTX 3050 da 4 GiB.
./build/bf16_stream --prepare --file data/weights-5GiB.bf16 --blocks 640
LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ./build/bf16_stream --file data/weights-5GiB.bf16 --blocks 640 --mode all \
  > results/all.csv 2> results/all.log
```

`--prepare` crea esclusivamente un file nuovo e chiama `fsync`. Non sovrascrive
file esistenti. Le dimensioni devono coincidere con quelle usate nella preparazione.
Il default è 64 blocchi (512 MiB), `m=1024`, `k=4096`, `n=16`, 8 thread CPU e
3 ripetizioni. Parametri modificabili: `--m`, `--k`, `--n`, `--blocks`,
`--threads`, `--repeats`, `--file`, `--full-check`.
Il file contiene solo `A`, in ordine `[blocco][riga][k]`, BF16 little endian;
`B` è generata deterministicamente in ordine column-major. I blocchi sono
moltiplicazioni indipendenti, non strati concatenati di una rete.

Il prefisso `LD_LIBRARY_PATH` nei comandi GPU seleziona la libreria driver WSL
per il singolo processo, senza modificare la configurazione del sistema.
È stato verificato dall'utente: il test GPU falliva senza questo prefisso
e passa con esso. Su Linux nativo omettere il prefisso WSL.

Modalità disponibili:

| Modalità | Percorso |
| --- | --- |
| `io` | letture sequenziali dirette, nessun calcolo |
| `cpu` | lettura e GEMM CPU, senza inizializzare CUDA |
| `sync` | lettura → H2D → GEMM → D2H → attesa, per ogni blocco |
| `async` | due slot pinned/device e due stream non bloccanti; attesa solo prima del riuso dello slot e al drenaggio finale |
| `all` | tutte le precedenti; ordine CPU/sync/async ruotato fra ripetizioni |

Le letture host sono esplicite e bloccanti (`pread`): nella modalità asincrona
possono sovrapporsi alle operazioni GPU del blocco precedente. H2D, GEMM e D2H
di uno slot sono ordinati nel suo stream. Un evento finale impedisce il riuso
prematuro di memoria host/device e output. Entrambe le modalità GPU allocano
due buffer identici, registrati con `cudaHostRegister`, e due stream.
Non si usa Unified Memory. Il numero di stream consente la sovrapposizione,
ma il guadagno effettivo dipende da dispositivo, carico e storage.

Con i default la memoria applicativa principale GPU è circa 16,3 MiB più
workspace e contesto cuBLAS; i buffer host pinned sono circa 16,1 MiB.
L'occupazione non cresce con la dimensione del file, salvo i piccoli campioni
di validazione. `--full-check` conserva tutti gli output e va usato su casi piccoli.

## Significato delle misure CSV

| Colonna | Misura |
| --- | --- |
| `read_ms`, `read_GiB_s` | somma delle durate host di `pread`, byte del file / durata |
| `h2d_ms`, `h2d_GiB_s` | somma degli intervalli fra eventi CUDA attorno alle copie di `A` |
| `compute_ms`, `compute_TFLOP_s` | GEMM CPU con clock monotono oppure GPU con eventi; operazioni = `2*m*k*n*blocks` |
| `d2h_ms` | somma degli intervalli CUDA per il ritorno di tutti gli output FP32 |
| `total_ms`, `effective_GiB_s` | tempo host dall'inizio della pipeline al drenaggio finale; byte del file / tempo totale |
| `checked`, `max_abs_error` | numero dei valori confrontati e massimo errore assoluto |

Le durate CUDA sono misurate sotto il carico della pipeline, possono includere
contesa e non sono benchmark isolati dei motori hardware. In asincrono le somme
dei tempi di fase **non vanno sommate** per ricostruire il totale. La misura totale
include letture, enqueue, attese e raccolta dei campioni, ma esclude allocazioni,
inizializzazione CUDA/cuBLAS, generazione di B, suo unico trasferimento iniziale,
warm-up e validazione FP64. Il warm-up esegue un blocco CPU oppure un GEMM per stream.
Per CPU e I/O i campi CUDA sono zero (non applicabili).
Per confrontare le modalità usare la mediana di `total_ms` delle ripetizioni;
speedup = mediana CPU / mediana GPU, oppure mediana sync / mediana async.

`O_DIRECT` evita la page cache Linux per i dati. Il buffer e gli offset sono
allineati a 4096 byte; nessun fallback silenzioso a letture buffered.
**In WSL2 il dispositivo visibile è un disco virtuale**: la misura descrive il
percorso filesystem/VHD/storage sottostante. Non prova la banda fisica del solo
NVMe e non elimina eventuali cache Windows, controller o unità. Posizionare il
file sul filesystem residente sull'NVMe desiderato; `/tmp` può essere tmpfs.
Non si svuotano cache globali e non si modificano driver o impostazioni.

Riferimenti tecnici: [cuBLAS BF16 GEMM](https://docs.nvidia.com/cuda/archive/12.0.1/cublas/index.html),
[memoria pinned e sovrapposizione CUDA](https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/).

## Suite V2

La suite riusa lo stesso file da 5 GiB senza scrivere nuovi dataset. `k=4096`
rimane fisso; cambiano `m` e il numero di blocchi per ottenere buffer per slot
da 4, 8, 16, 32 e 64 MiB. Per ciascun buffer confronta CPU, GPU sync e async
con `n=1,4,16`; aggiunge una baseline I/O per buffer. Una seconda fase confronta
cache GPU da 64/256 MiB con la baseline 0, a buffer 8 MiB per tutti i valori di n.
Sono 62 configurazioni, ciascuna con almeno 10 ripetizioni; i tempi di profiling
diagnostico sono separati. Lo sweep completo legge logicamente circa 3 TiB,
oltre ai warm-up, senza creare file grandi aggiuntivi. Può richiedere decine di minuti.

```bash
make
LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" python3 tests/cache.py
python3 tools/benchmark_v2.py
python3 tools/summarize_v2.py
```

`tools/benchmark_v2.py` è riprendibile e salva ogni configurazione appena completa.
Opzioni: `--stage buffers|cache|all`, `--file PATH`, `--output DIR`, `--threads 8`,
`--repeats 10` (minimo 10). Non sovrascrive risultati completi dello stesso binario;
se il binario cambia richiede una directory output differente. Un processo separato
per modalità mantiene interpretabile il picco RSS cumulativo di `getrusage`.
L'ordine delle configurazioni è mescolato con seed fisso 20261105.

Telemetria GPU globale ogni 200 ms tramite `nvidia-smi`; memoria e swap del processo
ogni 100 ms tramite `/proc/PID/status`. In caso di swap del processo lo sweep si
arresta senza cambiare la configurazione di swap. I byte pinned registrati e le
allocazioni device esplicite sono conteggiati nel C++; `cudaMemGetInfo` dà inoltre
uno snapshot globale dopo il warm-up. RSS HWM è misurato dal kernel a ogni passata.
I picchi della telemetria campionata possono perdere transitori molto brevi e
comprendono eventuali altri processi GPU. `VmPin`/`VmLck` possono non rappresentare
la memoria CUDA registrata in WSL; il conteggio applicativo è riportato separatamente.

`--cache-mib N` mantiene un prefisso di blocchi immutabili in VRAM fra le passate.
Il riempimento iniziale legge e trasferisce una volta il prefisso ed è riportato
in stderr (`cache_setup_bytes`, `cache_setup_ms`), fuori dal tempo di ogni passata.
Solo i miss passano per disco e H2D; `read_bytes`, `h2d_bytes` e `cache_hits`
sono espliciti nel CSV. Questa cache statica fornisce una baseline di riuso favorevole,
non simula routing MoE o LRU: uno scan ciclico completo con LRU più piccola del
working set avrebbe zero hit dopo il primo giro. I warm-up leggono due ulteriori
blocchi GPU (uno CPU) fuori timing per passata. La cache è limitata a 2048 MiB e
la dimensione effettiva è arrotondata a blocchi interi e limitata al dataset.

Profiling opzionale con strumenti già installati:

```bash
make profile trace
LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --output=results/example-profile ./build/bf16_stream_profile \
  --file data/weights-5GiB.bf16 --blocks 640 --n 1 --mode async --repeats 1 --profile

BENCH_TRACE_FILE=results/example-activities.csv \
LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ./build/bf16_stream_trace --file data/weights-5GiB.bf16 \
  --blocks 640 --n 1 --mode async --repeats 1 --profile
python3 tools/analyze_trace.py results/example-activities.csv
# Acquisizioni diagnostiche per tutti i buffer e n, preservando trace esistenti:
python3 tools/profile_v2.py
python3 tools/report_v2.py
```

Il target normale non dipende da NVTX o CUPTI. Quelli opzionali usano le librerie
già presenti, senza installazioni. Le letture sono annotate NVTX; il tracer CUPTI
registra attività kernel/copie e letture host nella stessa base temporale.
La sovrapposizione si calcola per intersezione delle unioni degli intervalli,
senza dedurla dal solo speedup. Un trace senza attività reali GPU non è considerato
una verifica di sovrapposizione. Non eseguire il profiler contemporaneamente allo sweep.

## Confronto con disco USB

`BENCHMARK_V2_STORAGE.md` documenta il confronto mirato scelto dall'utente: I/O
e GPU async n=1, buffer 64 MiB, cache disabilitata, 10 ripetizioni, stesso file
da 5 GiB su ext4 WSL, C:/DrvFS e D:/USB/DrvFS. I dati sono separati in
`results/v2/storage/`; `COMPARISON.md` e i risultati dello sweep V2 restano invariati.

Lo script di setup locale crea due copie esclusive, verifica SHA256 e registra
le directory temporanee in `datasets.json`: massimo 10 GiB aggiuntivi, da rimuovere
alla fine. Non eseguirlo di nuovo se il manifest esiste. I nomi dei volumi del
setup sono specifici del Katana: verificare l'audit prima di riusarlo altrove.
Il confronto è riprendibile con i file temporanei ancora presenti e il medesimo
binario. Le opzioni `--buffers`, `--ns`, `--modes` della suite selezionano sottoinsiemi
senza cambiare il benchmark C++.

```bash
# Su una nuova directory risultati, dopo audit e setup:
# python3 tools/storage_setup.py
python3 tools/storage_compare.py
python3 tools/report_storage.py
python3 tools/report_v2.py
# Solo dopo tutte le 60 passate:
python3 tools/storage_cleanup.py
```

Le query standard WMI forniscono contatori globali di lettura dei dischi Windows.
La diagnostica nativa opzionale in `tools/diagnostics/windows_storage.ps1` è stata
bloccata dall'antivirus e non è usata per i risultati: non sono state modificate
le protezioni o installate nuove dipendenze. Velocità USB negoziata e baseline
Windows nativa senza cache restano non disponibili.

`storage_compare.py` avvia anche la calibrazione I/O iniziale se non esistono suoi
file; se è già in esecuzione la attende. Dopo la pulizia i dataset temporanei non
sono più disponibili: per una nuova acquisizione preservare prima l'intera cartella
`results/v2/storage` con un nome diverso, poi rifare audit e setup. Non sovrascrivere
risultati storici e non riutilizzare un manifest appartenente a file rimossi.

## Catalogo delle tecniche

Il [catalogo delle tecniche e dei riferimenti](docs/INWIME_TECHNIQUE_WATCHLIST.md)
è un inventario in evoluzione. Distingue gli argomenti attribuiti alle discussioni
storiche dalle nuove voci e dagli approfondimenti della ricerca successiva,
esplicitando le provenienze ancora da confermare. Non costituisce una roadmap
né un'autorizzazione a modificare il runtime o avviare nuove prove.

## Runtime CPU: checkpoint segmentati

L'[incremento 4](docs/RUNTIME_CPU_INCREMENT_4.md) aggiunge tensori multi-shard,
compatibilità manifest v1/v2, generazione BF16 scalabile e verifiche riproducibili.
Dimostra accesso a un checkpoint da 12 GiB oltre la RAM WSL e scansione progressiva
di un tensore da 6 GiB; il forward completo oltre RAM resta non dimostrato.
Strumenti: `python3 -m tools.checkpoint4 --help` e
`python3 -m tools.benchmark_increment4 --help`. Il generatore esegue soltanto
l'audit senza `--execute`; payload in `checkpoints/`, fuori da Git.

## Runtime CPU: inferenza completa oltre RAM

L'[incremento 5](docs/RUNTIME_CPU_INCREMENT_5.md) introduce un adapter CPU C opzionale
per espansione BF16 esatta e GEMV FP64 con tile che possono attraversare righe e
spezzare riduzioni. Il percorso Python resta disponibile; il target CPU non richiede CUDA.

```bash
make cpu-kernel
python3 -m pytest -q tests/test_gemv_cpu.py tests/test_checkpoint5.py
# Solo audit e preventivo; nessuna scrittura dei 12 GiB senza --execute:
python3 -m tools.checkpoint5 checkpoints/nuovo-decoder
# Il verificatore richiede un checkpoint già esistente e output nuovo:
python3 -m tools.verify_increment5 checkpoints/inc5-dense-12g \
  --mode sync --output results/nuova-inferenza.json
```

La prova usa un decoder denso sintetico completo e originale BF16, senza tokenizer
o pesi addestrati. Il rapporto distingue pesi realmente elaborati, limite del processo,
RAM WSL, RAM fisica host, verifiche numeriche complete e controlli parziali sul modello grande.

## Runtime CPU: safetensors BF16 in posto

L'[incremento 6](docs/RUNTIME_CPU_INCREMENT_6.md) aggiunge una sorgente safetensors
BF16, singola o multi-shard con indice, selezionata con `source='safetensors'` in
`CPURuntime`, `minimum_plan` e `StreamedGEMV`. Riusa letture limitate, lease, pipeline,
aritmetica FP64 e transazioni KV. I file originali restano immutati; nessuna conversione
o quantizzazione dei pesi. Il descriptor esterno `safetensors.json` contiene hash
attesi, riferimenti e, per il decoder sintetico, binding e configurazione espliciti.

```bash
make cpu-kernel
python3 -m pytest -q tests/test_safetensors_source.py
```

Le [evidenze](results/increment6/README.md) confrontano baseline, candidato v2 e
candidato safetensors, e misurano RSS/I/O su fixture controllate. Questo supporta
il contenitore reale, non ancora il grafo, tokenizer e logits di un modello pubblico.
Nessun nuovo backend GPU, cache VRAM o MTP è incluso.

## Primo modello pubblico: Llama / SmolLM2

L'[incremento 7](docs/RUNTIME_CPU_INCREMENT_7.md) aggiunge un adapter Llama con
RoPE, GQA, tokenizer ufficiale e greedy decoding su SmolLM2-135M BF16 originale.
I pesi vengono letti a tile; PyTorch/Transformers servono soltanto all'oracolo
isolato. **Gate numerico risolto:** parità completa Transformers standard FP32 e
riferimento PyTorch realmente FP64 superate alle tolleranze iniziali. Il
confronto standard FP64 rimane un diagnostico obbligatorio, con il precedente
fallimento conservato: RMSNorm, RoPE e softmax upstream usano internamente FP32.
Il runtime InWiMe non è stato modificato per imitarli. Non è una nuova prova oltre RAM fisica.

```bash
make cpu-kernel
python3 -m pytest -q tests
# Con tokenizers installato nel proprio ambiente e checkpoint già verificato:
.venv-oracle7/bin/python -m tools.generate7 checkpoints/smollm2-135m-93efa2f
```

## Modello reale sotto il limite del processo

L'[incremento 8](docs/RUNTIME_CPU_INCREMENT_8.md) esegue SmolLM2-1.7B originale
BF16 (3,423 GB di pesi unici attivi) con **RLIMIT_AS 128 MiB**, CPU FP64,
prefill di cinque token e tre decode. Parità completa Transformers standard FP32
su logits, residui di tutti i layer e KV; risultati identici fra sync/pipeline,
originale/multi-shard e forward completo/incrementale. **395 test PASS**;
gate numerico del 7 preservato, incluso il FAIL diagnostico FP64 standard.

Picco RSS osservato circa 92 MB, decode mediano circa 2,74 s/token, cache OS calda.
La prova supera il limite del processo, mentre i pesi restano sotto la RAM WSL
e quella fisica host. Nessuna quantizzazione o modifica all'adapter/kernel.
L'oracolo 1.7B è FP32 e risiede in un processo separato; nessuna parità FP64 1.7B
o prestazione NVMe cold dichiarata. [Evidenze e comandi](results/increment8/README.md).

## Oltre la RAM WSL con un LLM reale

L'[incremento 9](docs/RUNTIME_CPU_INCREMENT_9.md) aggiunge un adapter Qwen2
(bias Q/K/V, head non condivisa) ed esegue **Qwen/Qwen2.5-7B originale BF16**:
**14.141.295.616 byte unici di pesi attivi** contro `MemTotal` WSL di
11.483.848.704 byte, prefill di cinque token e tre decode, in un cgroup v2
transitorio con `memory.max` 2 GiB e `memory.swap.max` 0. Parità completa con
oracoli Transformers indipendenti a blocchi: standard FP32 e FP64 puro superati,
diagnostico FP64 standard FAIL grezzo conservato. Decode sync mediano circa
13,3 s/token con letture realmente servite dal disco (circa 14 GB per token).
SmolLM2-1.7B verificato sotto lo stesso limite di 2 GiB dopo evizione mirata della page cache.
Non dimostra il superamento della RAM fisica host né prestazioni pratiche.
La [revisione](docs/REVIEW_INCREMENT_9.md) ha reso il gate fail-closed sulle
mutazioni provate (80 più 13 aggiramenti trovati da una seconda revisione, con
limiti residui dichiarati) e ha sanificato i percorsi nelle evidenze
dell'incremento 9, senza ripetere misure. Le evidenze degli incrementi 4–8 e
V2 contengono ancora percorsi locali: sanificarle è una decisione in sospeso.
[Evidenze, gate A–H e comandi](results/increment9/README.md).

## Licenza

Il codice di InWiMe è distribuito con licenza [Mozilla Public License 2.0](LICENSE) (MPL-2.0). I Checkpoint dei modelli non fanno parte del repository e restano soggetti alle licenze dei rispettivi autori.
