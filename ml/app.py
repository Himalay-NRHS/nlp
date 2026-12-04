"""Local demo page: classify a ticket and show test-set metrics. Local only (127.0.0.1, no auth).

Run: python -m ml.app   then open http://127.0.0.1:7860
"""
import json
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr  # noqa: E402

from .config import REPORTS, TASKS  # noqa: E402
from .predict import MODELS  # noqa: E402
from .preprocess import clean  # noqa: E402

_cache = {}


def classify(subject, body, model_name):
    load, path = MODELS[model_name]
    if not path.exists():
        raise gr.Error(f"{model_name} is not trained yet")
    model = _cache.setdefault(model_name, load(path))
    probs = model.predict_proba([clean(subject, body)])
    return [{c: float(p) for c, p in zip(model.classes[t], probs[t][0])} for t in TASKS]


def metrics_table():
    path = REPORTS / "metrics.json"
    if not path.exists():
        return "Run `python -m ml.evaluate` first."
    report = json.loads(path.read_text())
    rows = ["| Model | Queue acc | Queue macro-F1 | Priority acc | Priority macro-F1 |", "|---|---|---|---|---|"]
    for name, m in report["models"].items():
        rows.append(f"| {name} | " + " | ".join(f"{m[t]['accuracy']:.3f} | {m[t]['macro_f1']:.3f}" for t in TASKS) + " |")
    return f"Test set: {report['n_test']} tickets\n\n" + "\n".join(rows)


with gr.Blocks(title="Ticket classifier") as demo:
    gr.Markdown("# Support-ticket classifier")
    with gr.Row():
        with gr.Column():
            subject = gr.Textbox(label="Subject", value="VPN down")
            body = gr.Textbox(label="Body", lines=6, value="I can't connect to the VPN since this morning.")
            model = gr.Radio(list(MODELS), value="tfidf_logreg", label="Model")
            btn = gr.Button("Classify", variant="primary")
        with gr.Column():
            queue = gr.Label(label="Queue", num_top_classes=3)
            priority = gr.Label(label="Priority", num_top_classes=3)
    gr.Markdown("## Test-set results")
    table = gr.Markdown(metrics_table())
    btn.click(classify, [subject, body, model], [queue, priority])
    demo.load(metrics_table, None, table)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
