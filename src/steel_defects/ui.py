"""Gradio UI for the inspector: upload → FastAPI /predict → boxes + table; journal tab."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
import httpx
from pydantic_settings import BaseSettings, SettingsConfigDict

MIN_THRESHOLD = 0.3
TABLE_HEADERS = ["class", "confidence", "x1", "y1", "x2", "y2"]
HISTORY_HEADERS = ["id", "date (UTC)", "filename", "model", "defects"]

Box = tuple[int, int, int, int]


class UiSettings(BaseSettings):
    """Where the API lives and where the UI listens."""

    model_config = SettingsConfigDict(env_prefix="STEEL_", extra="ignore")

    api_url: str = "http://127.0.0.1:8000"
    ui_host: str = "127.0.0.1"
    ui_port: int = 7860


@dataclass(frozen=True)
class LastInspection:
    """Last /predict response, kept in gr.State for re-filtering."""

    file_path: str
    inspection_id: int
    inference_ms: float
    detections: list[dict[str, Any]]


def render(last: LastInspection, threshold: float) -> tuple[Any, list[list[Any]], str]:
    """Annotated image, table rows and summary for the current threshold."""
    shown = visible(last.detections, threshold)
    summary = (
        f"**Inspection #{last.inspection_id}** · showing {len(shown)} of "
        f"{len(last.detections)} detections (confidence ≥ {threshold:.2f})"
        f" · model {last.inference_ms:.0f} ms"
    )
    return (
        (last.file_path, to_annotations(last.detections, threshold)),
        to_rows(last.detections, threshold),
        summary,
    )


def visible(detections: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    return [d for d in detections if d["confidence"] >= threshold]


def to_annotations(detections: list[dict[str, Any]], threshold: float) -> list[tuple[Box, str]]:
    return [
        ((round(d["x1"]), round(d["y1"]), round(d["x2"]), round(d["y2"])), d["class_name"])
        for d in visible(detections, threshold)
    ]


def to_rows(detections: list[dict[str, Any]], threshold: float) -> list[list[Any]]:
    return [
        [
            d["class_name"],
            round(d["confidence"], 3),
            round(d["x1"]),
            round(d["y1"]),
            round(d["x2"]),
            round(d["y2"]),
        ]
        for d in visible(detections, threshold)
    ]


def _api_error(response: httpx.Response) -> gr.Error:
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    return gr.Error(f"API error {response.status_code}: {detail}")


def predict(
    file_path: str | None, threshold: float, settings: UiSettings
) -> tuple[Any, list[list[Any]], str, Any]:
    if file_path is None:
        raise gr.Error("Upload an image first")

    path = Path(file_path)
    try:
        with path.open("rb") as f:
            response = httpx.post(
                f"{settings.api_url}/predict", files={"file": (path.name, f)}, timeout=60.0
            )
    except httpx.HTTPError as e:
        raise gr.Error(f"API is unavailable: {e}") from e
    if response.status_code != 200:
        raise _api_error(response)

    data = response.json()
    last = LastInspection(
        file_path=file_path,
        inspection_id=data["inspection_id"],
        inference_ms=data["inference_ms"],
        detections=data["detections"],
    )
    return *render(last, threshold), last


def refilter(last: LastInspection | None, threshold: float) -> tuple[Any, list[list[Any]], str]:
    if last is None:
        return None, [], ""
    return render(last, threshold)


def load_history(settings: UiSettings) -> list[list[Any]]:
    try:
        response = httpx.get(f"{settings.api_url}/history", params={"limit": 20}, timeout=10.0)
    except httpx.HTTPError as e:
        raise gr.Error(f"API is unavailable: {e}") from e
    if response.status_code != 200:
        raise _api_error(response)

    return [
        [
            d["id"],
            d["inspection_date"][:19].replace("T", " "),
            d["filename"],
            d["model"],
            d["num_detections"],
        ]
        for d in response.json()
    ]


def build_ui(settings: UiSettings) -> gr.Blocks:
    demo = gr.Blocks(title="Steel defect inspection")
    with demo:
        last = gr.State(None)

        with gr.Tab("Inspection"):
            with gr.Row():
                file_in = gr.File(label="Steel sheet image", file_types=["image"])
                image_out = gr.AnnotatedImage(label="Detections")
            threshold = gr.Slider(
                MIN_THRESHOLD, 1.0, value=MIN_THRESHOLD, step=0.05, label="Confidence threshold"
            )
            run = gr.Button("Inspect", variant="primary")
            summary = gr.Markdown()
            table = gr.Dataframe(headers=TABLE_HEADERS, interactive=False)

            run.click(
                lambda path, thr: predict(path, thr, settings),
                inputs=[file_in, threshold],
                outputs=[image_out, table, summary, last],
            )
            threshold.change(
                refilter, inputs=[last, threshold], outputs=[image_out, table, summary]
            )

        with gr.Tab("History"):
            refresh = gr.Button("Refresh")
            history = gr.Dataframe(headers=HISTORY_HEADERS, interactive=False)
            refresh.click(lambda: load_history(settings), outputs=history)
    return demo


def main() -> None:
    settings = UiSettings()
    build_ui(settings).launch(server_name=settings.ui_host, server_port=settings.ui_port)


if __name__ == "__main__":
    main()
