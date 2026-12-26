# Instalação e processamento local

Use macOS com Accelerate, Clang, FFmpeg, uv e Python 3.11. No primeiro uso em outro Mac, execute na pasta do projeto

```sh
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r restoration/neural.txt
uv pip install --no-deps clearvoice==0.1.2
python -m restoration.fetch ../Podcast/Lab/models
python -m unittest discover -s restoration -t .
./master.py gravacao.wav -o final.wav
```

O instalador baixa o modelo MossFormer2 SE 48K e confere o SHA-256 antes do uso. Para mudar a pasta de modelos, use o mesmo caminho no instalador e em `master.py --models PASTA`. Após a instalação, a inferência roda localmente. Reserve cerca de 5 GB livres por hora de gravação. O programa trabalha em blocos de oito segundos com um segundo de contexto em cada lado.

## Sequência padrão

1. ClearVoice reduz o ruído. O programa recupera o nível da fala da entrada pela razão entre os percentis 95 de RMS em janelas de 50 ms. Antes do perfil adaptativo, mistura 85% do sinal tratado com 15% do original. Use `--clearvoice-mix 1` para reproduzir o padrão anterior ou `--clearvoice-mix 0` para pular o ClearVoice. Valores intermediários controlam a mistura linear no modo Combinado. A opção `--strength` continua controlando apenas o Timbre C.
2. O perfil estima ganhos em 49 bandas a cada 10 ms com base no nível, nos harmônicos e no ruído. A tabela `restoration/sala-profile.npz` guarda coeficientes agregados, fase e coerência. O ajuste original usou 14 trechos de 16 segundos da mesma captação, separados do minuto de teste. Para outro microfone ou voz, avalie primeiro uma amostra.
3. A voz restaurada entra perto de −18,6 LUFS na Sala Plus, que controla a dinâmica e acrescenta uma sala curta.
4. O Timbre C ajusta corpo e presença. O arquivo final busca −19 LUFS e respeita o teto de −1 dBTP.

## Desempenho e privacidade

O padrão `--device auto` usa Metal quando disponível. Se a inferência falhar no Metal, o ClearVoice recomeça na CPU. Use `--device cpu` ou `--device mps` para exigir um dispositivo. O log estima o tempo restante de cada etapa em blocos e mede a duração das etapas e o tempo total.

O Combinado guarda o áudio isolado antes da mistura em `../Podcast/Lab/.cache/clearvoice`. A chave depende do conteúdo da entrada, do modelo, da versão do processamento e do dispositivo. Cada hora ocupa cerca de 690 MB por dispositivo. Os arquivos ficam até a remoção manual. Use `--cache-dir PASTA` para mudar o destino ou `--no-cache` para ignorar o cache e evitar novas cópias. A verificação de integridade rejeita arquivos alterados.

## Comparar o corpo da voz

A opção experimental `--adaptive-body` mantém um ajuste constante por gravação para evitar que a voz mude de timbre a cada frase. O padrão continua desligado.

```sh
./master.py gravacao.wav -o padrao.wav
./master.py gravacao.wav --adaptive-body -o corpo.wav
```

O perfil aproveita o espectro já calculado após a restauração. Em cada bloco, mede as três bandas em relação a 400–2200 Hz nos 30% de quadros com mais energia nessa região. Ignora quadros abaixo de −60 dB e blocos com menos de 50 quadros ativos. A mediana por banda reduz a influência de trechos atípicos.

As referências aproximadas de −27, −18,5 e −9,5 dB vêm do minuto usado para calibrar o Timbre C. Depois de uma tolerância de 2 dB, o filtro compensa 60% do déficit, com tetos de 1,5 dB em 80–120 Hz, 3 dB em 120–200 Hz e 2 dB em 200–320 Hz. O reforço diminui quando a soma dos graves se aproxima de −9 dB em relação aos médios. Acima disso, ou sem dados suficientes, o ajuste é zero.

O Timbre C aplica essa curva na mesma filtragem do acabamento. `--strength` controla a curva original de forma independente. Os valores no log representam os ganhos de pico solicitados por banda. A diferença audível depende da energia da voz em cada frequência. Compare antes de usar em outra captação.

## Diagnóstico

`restore.py` e `master.py` têm o mesmo fluxo padrão. Use `--master none` para exportar a restauração sem a sala e sem o acabamento. Para isolar um método, use `--engine profile` ou `--engine clearvoice`. Esses modos omitem o Timbre C. Somente o modo profile aceita `--distant INÍCIO-FIM` em segundos para tratar uma fala distante com ClearVoice.

O modo experimental `--engine resemble` requer também `uv pip install --no-deps resemble-enhance==0.0.1` e `python -m restoration.fetch ../Podcast/Lab/models --engine resemble`.

Para testar a referência histórica com 100% de ClearVoice na CPU e sem cache, execute `python test.py ../Podcast/Original-120-180.wav ../Podcast/Timbre/C.wav`. O teste verifica a proteção contra sobrescrita e exige erro RMS pelo menos 55 dB abaixo da referência. Acrescente `--long` para uma segunda execução com dois minutos.
