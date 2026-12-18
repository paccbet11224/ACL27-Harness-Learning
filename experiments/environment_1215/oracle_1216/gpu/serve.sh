set -eu
cd "$(dirname "$0")"
device=$1
m=$2
port=$3
free=$(nvidia-smi -i "$device" --query-gpu=memory.free --format=csv,noheader,nounits)
[ "$free" -gt 32000 ] || exit 8
test -s "build/bin/llama-server"
test -s "$m-GGUF.gguf"
extra=()
case "$m" in
Qwen3-*) extra=(--chat-template-kwargs '{"enable_thinking":false}' --reasoning-budget 0);;
Qwen2.5-*) extra=(--chat-template-file /q/qwen25_tools.jinja);;
esac
exec docker run --name "oracle1216_$port" --rm --gpus "device=$device" --cpus=5 --memory=15g -u "$(id -u):$(id -g)" -v "$PWD/build:/q/build:ro" -v "$PWD/qwen25_tools.jinja:/q/qwen25_tools.jinja:ro" -v "$PWD/$m-GGUF.gguf:/model.gguf:ro" -p "127.0.0.1:$port:8080" --entrypoint /q/build/bin/llama-server pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel -m /model.gguf -ngl 99 -t 4 -tb 4 -c 98304 -np 8 -a "$m" --host 0.0.0.0 --port 8080 --no-context-shift --jinja "${extra[@]}"
