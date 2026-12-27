# InWiMe · Licenze e riuso del codice

Verifica del 21 dicembre 2026 sul ramo principale di [francescodifilippo/inwime · f7e0d956](https://github.com/francescodifilippo/inwime/blob/f7e0d95696e8e8ca399a6bf061c5c447be33d027/LICENSE), distribuito sotto MPL-2.0. I collegamenti ai progetti identificano le revisioni esaminate.

**Decisione.** I nove progetti del confronto iniziale hanno licenze principali permissive, cinque MIT e quattro Apache-2.0. È possibile mantenere la MPL-2.0 di InWiMe e integrare le porzioni compatibili rispettando le condizioni originarie. Il controllo si ripete sui file effettivamente scelti prima dell'importazione. Tra i riferimenti aggiuntivi, LoopSpec resta escluso dal riuso diretto. Iris è un'implementazione originale che riutilizza i contatori interni e Starlette già presente. Non incorpora codice, risorse grafiche o pacchetti dei progetti esaminati.

## Progetti del confronto iniziale

| Progetto e revisione | Licenza principale | Decisione per InWiMe |
|---|---|---|
| [inspirewind/Urbilateria · b491589a](https://github.com/inspirewind/Urbilateria/blob/b491589adf21321efe216e09347c4be3b533a40c/LICENSE) | MIT | Possibile riuso di parti Rust. Valutare separatamente dipendenze della UI e del runtime dichiarate in [Cargo.toml](https://github.com/inspirewind/Urbilateria/blob/b491589adf21321efe216e09347c4be3b533a40c/Cargo.toml). |
| [OpenCPIL/prima.cpp · 288df6a2](https://github.com/OpenCPIL/prima.cpp/blob/288df6a2cc2120387e12d6f40798f30cc525c9ea/LICENSE) | MIT | Mantenere gli avvisi ggml e prima.cpp. I due header C++ di ZeroMQ sono MIT. Per la libreria collegata conta la versione, come indicato sotto. |
| [JustVugg/colibri · 3f367b9b](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/LICENSE) | Apache-2.0 | Conservare [NOTICE](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/NOTICE) e gli [avvisi di terzi](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/THIRD_PARTY_NOTICES.md) applicabili. Codice ds4 MIT, componenti Metal con provenienze diverse e librerie opzionali come CUTLASS BSD-3-Clause vanno distinti. |
| [exo-explore/exo · a60b9569](https://github.com/exo-explore/exo/blob/a60b95698ca81737d367443674dd5563cbc9559b/LICENSE) | Apache-2.0 | Per l’orchestrazione distribuita isolare il componente da importare. Controller, interfaccia e backend MLX possono avere dipendenze differenti. |
| [b4rtaz/distributed-llama · 88e1cf34](https://github.com/b4rtaz/distributed-llama/blob/88e1cf3435a97c66472089afb5a2ba88f8144ea9/LICENSE) | MIT | Conservare copyright e testo MIT per le porzioni di comunicazione o inferenza distribuita eventualmente importate. |
| [ggml-org/llama.cpp · 50283ac0](https://github.com/ggml-org/llama.cpp/blob/50283ac0e2d0eb3ff3b7b12cbf24cb46ffad9abb/LICENSE) | MIT | Per RPC tracciare i sorgenti usati e il backend. Verificare anche la directory [licenses](https://github.com/ggml-org/llama.cpp/tree/50283ac0e2d0eb3ff3b7b12cbf24cb46ffad9abb/licenses) e il codice vendorizzato. |
| [bigscience-workshop/petals · 22afba62](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/LICENSE) | MIT | Riuso possibile per i sorgenti coperti. La rete di dipendenze e le condizioni dei modelli richiedono un controllo separato. |
| [risingsunomi/dllm · 17e10027](https://github.com/risingsunomi/dllm/blob/17e10027e13b03a9c655ebe5cf63782d93b33993/LICENSE) | Apache-2.0 | Applicare gli obblighi Apache ai file selezionati. Il riferimento verificato è risingsunomi/dllm. |
| [FMInference/FlexLLMGen · 004ffef8](https://github.com/FMInference/FlexLLMGen/blob/004ffef82b46e8dc8685c55d0cdda650bdaf1269/LICENSE) | Apache-2.0 | Per lo spostamento dei pesi tra memorie isolare il codice principale da benchmark e componenti di terzi. |

## Dipendenze e altri progetti considerati

| Progetto e revisione | Licenza principale | Decisione per InWiMe |
|---|---|---|
| [zeromq/libzmq · 46493370](https://github.com/zeromq/libzmq/blob/46493370217ac135246617fa2f6ac819d8b61bfc/LICENSE) | MPL-2.0 | Conservare gli avvisi e rendere disponibili i sorgenti dei file coperti in caso di distribuzione in forma eseguibile. Verificare il tag effettivamente usato. |
| [ERGO-Code/HiGHS · ae2dc9ee](https://github.com/ERGO-Code/HiGHS/blob/ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da/LICENSE.txt) | MIT | Verificare anche [THIRD_PARTY_NOTICES.md](https://github.com/ERGO-Code/HiGHS/blob/ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da/THIRD_PARTY_NOTICES.md), incluso AMD con licenza BSD a tre clausole. |
| [zeromq/cppzmq · c5b2f52c](https://github.com/zeromq/cppzmq/blob/c5b2f52c62e1bae0cfb09e2e1c42ce92929543a2/LICENSE) | MIT | Gli header cppzmq e la libreria libzmq hanno licenze distinte. |
| [lyogavin/airllm · 0c0e323e](https://github.com/lyogavin/airllm/blob/0c0e323e034c6d65dc31fb3ed1c5d893ca0ae3ff/LICENSE) | Apache-2.0 | Riuso valutabile per caricamento a strati. Fissare versioni e dipendenze dei backend selezionati. |
| [heyobi/LazyLora · 2d9506bc](https://github.com/heyobi/LazyLora/blob/2d9506bc92d83def0f7a06b59a03cbd82df0f742/LICENSE) | Apache-2.0 | Separare il codice dai materiali del progetto. Il [NOTICE](https://github.com/heyobi/LazyLora/blob/2d9506bc92d83def0f7a06b59a03cbd82df0f742/NOTICE) specifica anche CC BY 4.0, CC0 e materiali derivati con CC BY-SA 3.0. |
| [pavolbauer/colibri-qlora · fde7a2a1](https://github.com/pavolbauer/colibri-qlora/blob/fde7a2a108ec06affb2ce5f5d8998bb99714761b/LICENSE) | Apache-2.0 | Verificare separatamente modelli, pesi adattati e componenti per il training. |
| [RenyuanLIU/LeanStream · 6900df5f](https://github.com/RenyuanLIU/LeanStream/blob/6900df5f1db2ef7c3930792f14e41e03e4a8efe0/LICENSE) | MIT | Per il percorso di I/O esaminare stream_io.h e stream_io.cpp insieme alle dipendenze effettive prima dell’importazione. |
| [SNU-ARC/any-precision-llm · 372c732c](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/LICENSE) | MIT | Mantenere il copyright degli autori. Ogni esperimento sulla precisione resta separato dal percorso di riferimento. |
| [InferMatrixLab/vllm-rlt · cf624971](https://github.com/InferMatrixLab/vllm-rlt/blob/cf624971b866116c0e0ef1307452d45309824cbd/LICENSE) | Apache-2.0 | Controllare il [NOTICE](https://github.com/InferMatrixLab/vllm-rlt/blob/cf624971b866116c0e0ef1307452d45309824cbd/NOTICE) prima di estrarre componenti. |
| [kaist-flexml-lab/loopspec · 41aa710e](https://github.com/kaist-flexml-lab/loopspec/tree/41aa710ed7c9ce908cffa03597be5d1df19d7b56) | Assente | Nessuna licenza generale trovata nella revisione esaminata. Escludere codice, commenti, esempi e test dal riuso finché manca un permesso applicabile. |
| [FareedKhan-dev/kimi-k3-in-c · b26ee823](https://github.com/FareedKhan-dev/kimi-k3-in-c/blob/b26ee8231bfa4390545ef2aec3576fd834b92ba7/LICENSE) | Apache-2.0 | Il [NOTICE](https://github.com/FareedKhan-dev/kimi-k3-in-c/blob/b26ee8231bfa4390545ef2aec3576fd834b92ba7/NOTICE) distingue i componenti di terzi. Verificare separatamente la licenza dei pesi Kimi. |

**Caso prima.cpp.** Il requisito minimo per libzmq ammette versioni con obblighi diversi. Il [sorgente v4.3.2](https://github.com/zeromq/libzmq/blob/v4.3.2/src/zmq.cpp) riporta LGPL-3.0-or-later con eccezione per il collegamento di moduli indipendenti. L’eccezione riguarda il collegamento e non autorizza a ricopiare liberamente la libreria. La [v4.3.5](https://github.com/zeromq/libzmq/blob/v4.3.5/LICENSE) usa MPL-2.0. Se serve ZeroMQ, identificare la versione risolta e verificare pacchetto, eventuali patch e componenti inclusi. Per HiGHS, Kompute e gli strumenti esterni come fio registrare quali artefatti vengono davvero distribuiti.

## Dipendenze dirette di InWiMe

Versioni lette nel [pyproject.toml](https://github.com/francescodifilippo/inwime/blob/f7e0d95696e8e8ca399a6bf061c5c447be33d027/pyproject.toml). Iris non aggiunge dipendenze. I grafici usano il Canvas del browser con CSS e JavaScript incorporati.

| Licenza | Pacchetti dichiarati |
|---|---|
| Apache-2.0 | [huggingface_hub 2.4.0](https://pypi.org/project/huggingface_hub/2.4.0/), [tokenizers 0.23.3](https://pypi.org/project/tokenizers/0.23.3/), [transformers 5.24.0](https://pypi.org/project/transformers/5.24.0/) |
| BSD-3-Clause | [httpx2 2.16.2](https://pypi.org/project/httpx2/2.16.2/), [starlette 1.10.0](https://pypi.org/project/starlette/1.10.0/), [uvicorn 0.54.0](https://pypi.org/project/uvicorn/0.54.0/), [jinja2 3.1.6](https://pypi.org/project/jinja2/3.1.6/) |

## Come scegliere fra riuso e implementazione indipendente

1. **Verificare la necessità.** Descrivere il problema osservato, il risultato atteso e un test su input propri. Per esempio, un prefetch più profondo ha senso se riduce il tempo di attesa dei dati rispettando memoria e fedeltà dei risultati. Le letture logiche vanno confrontate con l’I/O attribuito al processo distinguendo cache calda e fredda.
2. **Per riutilizzare codice compatibile**, annotare URL, revisione, file, copyright, licenza, modifiche e dipendenze. Per MIT conservare avviso di copyright e permesso. Per BSD conservare anche condizioni e dichiarazioni di esclusione della garanzia rispettando il vincolo sull’uso dei nomi. Per Apache-2.0 includere la licenza, indicare le modifiche sui file interessati, preservare le attribuzioni pertinenti e riprodurre le parti applicabili di NOTICE. La concessione brevettuale Apache ha l’ambito definito nella sezione 3.
3. **Per un componente con vincoli incompatibili o permessi assenti**, partire da una pubblicazione, da una specifica pubblica o dal comportamento osservabile durante un uso legittimo. Documentare input, output, vincoli e invarianti. Scrivere struttura, codice e test propri. Evitare traduzioni riga per riga, sequenze espressive distintive, commenti e dati di prova copiati. Per LoopSpec si può valutare la sovrapposizione fra proposta e verifica dei token solo se utile al motore. Nessun algoritmo di LoopSpec è stato importato o riscritto per Iris.
4. **Prima della distribuzione**, verificare obblighi dei file MPL modificati e accesso ai relativi sorgenti, poi licenze negli artefatti reali, dipendenze transitive, eventuali contratti e brevetti. Se restano dubbi sul diritto di riuso, ottenere un permesso o escludere la componente.

La verifica riguarda i testi principali, alcune eccezioni specifiche e le dipendenze dirette dichiarate. Restano fuori l’inventario completo dei binari e delle dipendenze transitive, i singoli checkpoint, i dataset e una ricerca brevettuale. È una valutazione tecnica preliminare.

## Fonti per le decisioni

- [Mozilla sulla compatibilità di MIT, BSD e Apache-2.0 con MPL-2.0](https://www.mozilla.org/en-US/MPL/2.0/permissive-code-into-mpl/) e [FAQ sulla distribuzione dei sorgenti](https://www.mozilla.org/en-US/MPL/2.0/FAQ/).
- [Testo MIT](https://opensource.org/license/mit), [BSD-3-Clause](https://opensource.org/license/bsd-3-clause) e [Apache-2.0, in particolare sezioni 3 e 4](https://www.apache.org/licenses/LICENSE-2.0.html).
- [Direttiva 2009/24/CE, articoli 1 e 5](https://eur-lex.europa.eu/legal-content/IT/TXT/?uri=CELEX%3A32009L0024) e [Corte di giustizia UE, SAS Institute, C-406/10](https://curia.europa.eu/site/upload/docs/application/pdf/2012-05/cp120053it.pdf) sulla distinzione fra funzionalità ed espressione del programma.
- [GitHub sui repository senza licenza](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository) e [Ufficio europeo dei brevetti sulle invenzioni digitali](https://www.epo.org/en/news-events/in-focus/digital-innovations/patentability-digital-inventions).
