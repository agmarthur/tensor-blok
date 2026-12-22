#!/bin/sh
# Abre o Tensor Blok (compila na primeira vez). Feche o terminal para encerrar.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
PATH="$HOME/.cargo/bin:$PATH"
url=http://127.0.0.1:7777/
# já aberto: só mostra a janela
if [ $# -eq 0 ] && curl -s -m 1 "$url" | grep -q "Tensor Blok"; then
    setsid -f google-chrome --app="$url" >/dev/null 2>&1 || xdg-open "$url"
    exit 0
fi
# Ctrl+Z só pausaria o programa, que continuaria segurando a porta: aqui ele é ignorado (use Ctrl+C)
trap '' TSTP
# um Tensor Blok pausado (Ctrl+Z) não responde e impede abrir outro
if [ $# -eq 0 ]; then
    pid=$(ss -ltnpH "sport = :7777" | sed -n 's/.*"tensorblok",pid=\([0-9]*\).*/\1/p')
    case $(ps -o stat= -p "${pid:-0}") in T*)
        echo "Há um Tensor Blok pausado (Ctrl+Z) segurando a porta. Um modelo treinado nele e não salvo será perdido."
        printf "Encerrar o antigo e abrir de novo? [s/N] "
        read -r r
        case $r in [sS]*) ;; *) echo "Nada foi fechado. Para voltar a ele, digite fg no terminal onde foi aberto."; exit 1 ;; esac
        kill "$pid"; kill -CONT "$pid"
        while kill -0 "$pid" 2>/dev/null && ss -ltnH "sport = :7777" | grep -q .; do sleep 0.1; done ;;
    esac
fi
cargo build --release || { echo "Falha ao compilar. Enter para sair."; read -r _; exit 1; }
./target/release/tensorblok "$@" || { echo "Pressione Enter para sair."; read -r _; }
