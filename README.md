# Tensor Blok

Monte redes neurais e pequenos LLMs ligando blocos, treine e teste na GPU via Vulkan.

![Mini LLM montado em blocos, treinado e gerando texto](imagens/mini-llm.png)

*Um mini LLM de 612 mil parâmetros após 500 passos de treino, com quantização em 4 bits e texto gerado.*

![Rede que classifica a espiral, com o mapa do que ela aprendeu](imagens/espiral.png)

*Classificação da espiral: a curva de treino e, à direita, o mapa do que a rede aprendeu.*

## Abrir

Precisa de Linux, [Rust](https://rustup.rs) recente e uma GPU com driver Vulkan.

    ./tensorblok.sh

Na primeira vez ele compila o programa.
O editor abre em <http://127.0.0.1:7777> (só neste computador). Feche o terminal para encerrar.

## Usar

1. Escolha um item em **Exemplos…** ou clique/arraste os blocos da esquerda.
2. Ligue uma saída (direita) a uma entrada (esquerda). Clique no fio para tirar.
   - **Bolinha azul**: dados da rede.
   - **Bolinha amarela**: um número. Toda configuração numérica é uma entrada: digite o valor ou ligue
     uma **Constante** (duplo clique na bolinha cria uma). A mesma constante pode alimentar vários blocos.
   - **Bolinha verde**: um modelo treinado. **Rosa**: o relatório do treino.
3. Ligue a última camada na entrada **rede** do bloco **Treinamento**. Nele ficam nº de treinos (passos) ou
   épocas, lote, taxa, otimizador etc. A perda é calculada dentro dele.
4. A linha do rodapé diz se a rede é válida, os parâmetros, a memória e quantas épocas serão feitas.
5. **Treinar**. Do Treinamento saem *modelo* (como ficou no fim), *melhor modelo* (o do passo com menor perda
   na validação) e *relatório*. Ligue-os nos blocos de depois do treino: eles rodam sozinhos no fim e mostram o
   resultado no próprio bloco. O ▶ de cada um roda de novo sem treinar outra vez.
   No painel de baixo há **Testar** (texto, valores ou um dígito) ou **Mapa** (tabelas de 1 ou 2 colunas).
6. **Salvar modelo** grava os pesos (`.tblk`); **Exportar** gera `.safetensors`; **Salvar projeto** baixa os blocos (`.json`).

Atalhos: Ctrl+Z / Ctrl+Shift+Z, Ctrl+D duplica, Shift+clique seleciona vários, Del exclui, Ctrl+roda dá zoom.

## Blocos

| Grupo | Blocos |
|---|---|
| Números | Constante, Conta (+ − × ÷) |
| Dados | texto (caractere ou BPE), tabela (espiral, luas, XOR, círculos, curva, CSV), imagens (dígitos gerados, MNIST) |
| Treino | Treinamento |
| Depois do treino | Quantizar (16, 8, 4 bits), Podar, Avaliar (compara vários modelos), Testar, Salvar modelo, Exportar (safetensors ou C), Salvar relatório |
| Linguagem | Embedding, Posição, Transformer (GPT ou Llama), Atenção (própria ou cruzada, posição rotativa), GRU |
| Camadas | Rede neural (escolhe os neurônios de cada camada), Linear, MLP, SwiGLU, Ativação (7 funções), LayerNorm, RMSNorm, Dropout |
| Visão | Conv2D, Residual, MaxPool, Recortes (para ViT), Achatar, Média global |
| Estrutura | Somar, Multiplicar, Concatenar (2 a 16 entradas), Dividir (2 a 8 saídas) |

**Rede neural** é o jeito mais simples: `Dados → Rede neural → Treinamento`. Escolha o nº de camadas e os
neurônios de cada uma; a camada de resposta é criada sozinha e imagens são achatadas.

Saídas extras: Dados → nº de saídas e tamanho; Embedding → tabela (ligue em "pesos" do Linear para
compartilhar); GRU → último estado.

Quantizar guarda as matrizes como inteiros, com uma escala por linha ou coluna (a que errar menos); vieses e
normalizações ficam em f32. Reduz o arquivo; a conta na GPU continua em f32, então não fica mais rápido.
Salvar e Exportar criam um nome novo se o arquivo já existir, a não ser que se escolha "Substitui".

Projetos antigos, com o bloco "Saída / perda", são convertidos ao abrir.

No CSV a última coluna é o alvo. Com `;` como separador, a vírgula é decimal (Excel em português).

## Linha de comando

    ./target/release/tensorblok treinar exemplos/mini-llm.json --salvar m.tblk
    ./target/release/tensorblok gerar m.tblk "O gato" 100
    cargo test --release        # confere os gradientes na GPU

## Desempenho medido na Radeon Pro WX 2100 (2 GB)

| Modelo | Parâmetros | Treino |
|---|---|---|
| Espiral (MLP) | 4,5 mil | ~90 mil exemplos/s |
| Dígitos (CNN) | 38 mil | ~2.500 exemplos/s, ~12 s no total |
| Mini LLM (3 camadas, contexto 64) | 612 mil | ~15 mil tokens/s, ~2,5 min |
| LLM de 6 camadas, 256 de largura, contexto 128 | 4,8 milhões | ~1.800 tokens/s |

## Limites

- Feito para uma GPU de 2 GB: o teto de memória é ~1,1 GB (`VRAM_BUDGET` em `src/train.rs`), ou seja,
  modelos de poucos milhões de parâmetros. Não dá para treinar nada do porte de um LLM comercial.
- Treino e contas em f32; não importa modelos prontos (GPT-2, Llama etc.).
- A geração recalcula o contexto inteiro a cada token (sem cache KV).
- O corpus de exemplo é de frases simples e repetitivas: o mini LLM só imita aquele estilo.
  Para algo mais interessante, use seu próprio `.txt` (quanto maior, melhor).
- Só Vulkan (sem OpenCL nem CUDA).

## Código

`src/kernels.rs` shaders WGSL · `src/gpu.rs` dispositivo e buffers · `src/autograd.rs` gradientes ·
`src/model.rs` grafo de blocos → rede · `src/train.rs` treino/geração/arquivo · `src/pipeline.rs` blocos de depois do treino ·
`src/server.rs` servidor local · `web/index.html` editor.
