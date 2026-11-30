"""Interfaz gráfica Tkinter (JPS).

Tkinter se importa de forma diferida dentro de :class:`App`, de modo que el
paquete pueda importarse y probarse en entornos sin servidor gráfico.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from . import config
from .errors import NeumoniaError
from .image_io import file_dialog_spec, read_image
from .reporting import generate_pdf_report, save_result_csv
from .service import analyze, format_prediction

DISPLAY_SIZE = (250, 250)


def resample_filter() -> object:
    """Devuelve el filtro de redimensionado compatible con la versión de Pillow."""
    resampling = getattr(Image, "Resampling", None)
    if resampling is not None and hasattr(resampling, "LANCZOS"):
        return resampling.LANCZOS
    return getattr(Image, "ANTIALIAS", Image.BICUBIC)


def resize_for_display(image: Image.Image, size: tuple[int, int] = DISPLAY_SIZE) -> Image.Image:
    """Redimensiona una imagen para mostrarla en la interfaz."""
    return image.resize(size, resample_filter())


def format_probability(value: float) -> str:
    """Formatea una probabilidad porcentual con dos decimales."""
    return f"{float(value):.2f}%"


def clear_text(widget: object) -> None:
    """Limpia un widget de texto desde ``1.0`` (índice válido, no una imagen)."""
    widget.delete("1.0", "end")


def csv_location(output_dir: Path | None = None) -> Path:
    """Ruta del CSV de la GUI, sin escribir fuera del directorio configurado."""
    return (output_dir or config.output_dir()) / "historial.csv"


class App:
    """Ventana principal; orquesta solo la capa de presentación."""

    def __init__(self, root: object | None = None) -> None:
        import tkinter as tk
        from tkinter import font, ttk

        self.root = root if root is not None else tk.Tk()
        self.root.title("Herramienta para la detección rápida de neumonía")
        self.root.geometry("815x560")
        self.root.resizable(0, 0)
        bold = font.Font(weight="bold")

        labels = {
            "Imagen Radiográfica": (110, 65),
            "Imagen con Heatmap": (545, 65),
            "Resultado:": (500, 350),
            "Cédula Paciente:": (65, 350),
            "Probabilidad:": (500, 400),
            "SOFTWARE PARA EL APOYO AL DIAGNÓSTICO MÉDICO DE NEUMONÍA": (122, 25),
        }
        for text, (x, y) in labels.items():
            ttk.Label(self.root, text=text, font=bold).place(x=x, y=y)

        self.patient_id = tk.StringVar()
        self.result = tk.StringVar()
        self.entry_id = ttk.Entry(self.root, textvariable=self.patient_id, width=10)
        self.entry_id.place(x=200, y=350)
        self.entry_id.focus_set()

        self.text_result = tk.Text(self.root, width=90, height=1)
        self.text_probability = tk.Text(self.root, width=90, height=1)
        self.text_result.place(x=610, y=350, width=90, height=30)
        self.text_probability.place(x=610, y=400, width=90, height=30)
        self.text_image = tk.Text(self.root, width=31, height=15)
        self.text_heatmap = tk.Text(self.root, width=31, height=15)
        self.text_image.place(x=65, y=90)
        self.text_heatmap.place(x=500, y=90)

        ttk.Button(self.root, text="Cargar Imagen", command=self.load_img_file).place(x=70, y=460)
        self.button_predict = ttk.Button(
            self.root, text="Predecir", state="disabled", command=self.run_model
        )
        self.button_predict.place(x=220, y=460)
        ttk.Button(self.root, text="Guardar", command=self.save_results_csv).place(x=370, y=460)
        ttk.Button(self.root, text="PDF", command=self.create_pdf).place(x=520, y=460)
        ttk.Button(self.root, text="Borrar", command=self.delete).place(x=670, y=460)

        self.array: object | None = None
        self.prediction: object | None = None
        self.report_id = 0
        self._display_images: list[object] = []

    def run(self) -> None:
        """Inicia el bucle de eventos."""
        self.root.mainloop()

    def load_img_file(self) -> None:
        """Solicita una imagen y la muestra en la interfaz."""
        from tkinter import END, filedialog
        from tkinter.messagebox import showerror

        from PIL import ImageTk

        filepath = filedialog.askopenfilename(title="Seleccione imagen", filetypes=file_dialog_spec())
        if not filepath:
            return
        try:
            self.array, preview = read_image(Path(filepath))
        except NeumoniaError as exc:
            showerror(title="Imagen", message=str(exc))
            return
        photo = ImageTk.PhotoImage(resize_for_display(preview))
        self._display_images.append(photo)
        self.text_image.image_create(END, image=photo)
        self.button_predict["state"] = "enabled"

    def run_model(self) -> None:
        """Ejecuta el análisis sobre la imagen cargada."""
        from tkinter import END
        from tkinter.messagebox import showerror, showinfo

        from PIL import ImageTk

        if self.array is None:
            showerror(title="Predicción", message="Cargue una imagen primero")
            return
        try:
            self.prediction = analyze(self.array, demo=config.is_demo_mode())
        except NeumoniaError as exc:
            showerror(title="Predicción", message=str(exc))
            return
        photo = ImageTk.PhotoImage(resize_for_display(Image.fromarray(self.prediction.heatmap)))
        self._display_images.append(photo)
        self.text_heatmap.image_create(END, image=photo)
        self.text_result.insert(END, self.prediction.label)
        self.text_probability.insert(END, format_probability(self.prediction.probability))
        if self.prediction.demo:
            showinfo(title="Resultado", message=format_prediction(self.prediction))

    def save_results_csv(self) -> None:
        """Guarda el resultado actual en el historial CSV."""
        from tkinter.messagebox import showerror, showinfo

        if self.prediction is None:
            showerror(title="Guardar", message="Aún no hay un resultado")
            return
        try:
            save_result_csv(
                self.patient_id.get(),
                self.prediction.label,
                self.prediction.probability,
                demo=self.prediction.demo,
                path=csv_location(),
            )
        except NeumoniaError as exc:
            showerror(title="Guardar", message=str(exc))
            return
        showinfo(title="Guardar", message="Los datos se guardaron con éxito.")

    def create_pdf(self) -> None:
        """Genera un PDF con el resultado actual."""
        from tkinter.messagebox import showerror, showinfo

        if self.prediction is None:
            showerror(title="PDF", message="Aún no hay un resultado")
            return
        destination = config.output_dir() / f"Reporte{self.report_id}.pdf"
        try:
            generate_pdf_report(
                destination,
                title="Resultado",
                lines=[format_prediction(self.prediction)],
                image=self.prediction.heatmap if self.prediction.demo else None,
            )
        except NeumoniaError as exc:
            showerror(title="PDF", message=str(exc))
            return
        self.report_id += 1
        showinfo(title="PDF", message=f"El PDF fue generado en {destination}")

    def delete(self) -> None:
        """Limpia campos e imágenes de la interfaz."""
        from tkinter.messagebox import WARNING, askokcancel

        if not askokcancel(title="Confirmación", message="Se borrarán todos los datos.", icon=WARNING):
            return
        self.patient_id.set("")
        for widget in (self.text_result, self.text_probability, self.text_image, self.text_heatmap):
            clear_text(widget)
        self._display_images.clear()
        self.array = None
        self.prediction = None
        self.button_predict["state"] = "disabled"
