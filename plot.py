
import json
from pathlib import Path
import plotly.graph_objects as go

# Папка проекта
root = Path(__file__).resolve().parent

# Загрузка результатов измерений
with open(root / "results.json", "r", encoding="utf-8") as file:
    data = json.load(file)

cpu = {}
gpu_naive = {}
gpu_shared = {}

# Обработка результатов
for item in data["benchmarks"]:
    if item["run_type"] != "iteration":
        continue

    name = item["name"]
    parts = name.split("/")
    n = int(parts[1])
    time = item["real_time"]

    if parts[0] == "BM_CPU":
        cpu[n] = time
    elif parts[0] == "BM_GPU_Naive":
        gpu_naive[n] = time
    elif parts[0] == "BM_GPU_Shared":
        gpu_shared[n] = time

sizes = sorted(
    set(cpu) & set(gpu_naive) & set(gpu_shared)
)

if not sizes:
    raise ValueError("No matching benchmark results")

# График реальной сложности
fig = go.Figure()

for name, values in [
    ("CPU", cpu),
    ("GPU Naive", gpu_naive),
    ("GPU Shared", gpu_shared)
]:
    fig.add_trace(go.Scatter(
        x=sizes,
        y=[values[n] for n in sizes],
        mode="lines+markers",
        name=name
    ))

fig.update_layout(
    title="Real complexity",
    xaxis_title="N",
    yaxis_title="Time, ms",
    xaxis_type="log",
    yaxis_type="log",
    template="plotly"
)

fig.write_html(str(root / "complexity.html"))

# График ускорения
fig = go.Figure()

for name, values in [
    ("CPU / GPU Naive",
     [cpu[n] / gpu_naive[n] for n in sizes]),

    ("CPU / GPU Shared",
     [cpu[n] / gpu_shared[n] for n in sizes]),

    ("GPU Naive / GPU Shared",
     [gpu_naive[n] / gpu_shared[n] for n in sizes])
]:
    fig.add_trace(go.Scatter(
        x=sizes,
        y=values,
        mode="lines+markers",
        name=name
    ))

fig.add_hline(
    y=1,
    line_color="black",
    line_width=2
)

fig.update_layout(
    title="Speedup",
    xaxis_title="N",
    yaxis_title="Speedup",
    xaxis_type="log",
    yaxis_type="log",
    template="plotly"
)

fig.write_html(str(root / "speedup.html"))

print("complexity.html created successfully")
print("speedup.html created successfully")
