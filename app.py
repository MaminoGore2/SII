import io
from pathlib import Path

import streamlit as st
import pandas as pd
from PIL import Image

from inference import load_model, analyze_image
from logging_utils import append_record, load_history
from report_utils import generate_pdf_report

st.set_page_config(
    page_title="Учёт велосипедов на парковке",
    layout="wide",
)

@st.cache_resource
def get_model():

    return load_model()

def main():
    st.title("Учёт велосипедов на парковке у метро")
    st.write(
        "Приложение для детекции, сегментации и учёта велосипедов на изображении "
        "велопарковки с использованием нейросетевой модели YOLOv8."
    )

    model = get_model()

    tab_main, tab_history = st.tabs(["Анализ изображения", "История и отчёт"])

    with tab_main:
        st.subheader("Ввод изображения")

        uploaded_file = st.file_uploader(
            "Загрузите фотографию парковки (JPG/PNG):",
            type=["jpg", "jpeg", "png"],
        )

        run_button = st.button("Запустить обработку")

        if run_button:
            if uploaded_file is None:
                st.warning("Сначала загрузите изображение.")
            else:
                source = "upload"
                original_filename = uploaded_file.name
                image_bytes = uploaded_file.read()
                image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

                with st.spinner("Обработка изображения моделью..."):
                    analysis_result = analyze_image(image, model)

                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("Исходное изображение")
                    st.image(image, use_column_width=True)

                with col2:
                    st.subheader("Результат детекции и сегментации")
                    st.image(
                        analysis_result["annotated_image"],
                        use_column_width=True,
                    )

                st.subheader("Статистика по объектам")

                counts = analysis_result["counts"]
                bicycle_count = analysis_result["bicycle_count"]
                occ_class = analysis_result["occupancy_class"]
                occ_label = analysis_result["occupancy_label"]

                if counts:
                    df_counts = pd.DataFrame(
                        [{"Класс": k, "Количество": v} for k, v in counts.items()]
                    )
                    st.table(df_counts)
                else:
                    st.info("Объекты не найдены.")

                st.markdown(
                    f"Общее число объектов: "
                    f"{sum(counts.values()) if counts else 0}  \n"
                    f"Число велосипедов: {bicycle_count}  \n"
                    f"Класс заполняемости: {occ_class} ({occ_label})  \n"
                    f"Время обработки: {analysis_result['processing_time']:.3f} с"
                )

                record = append_record(
                    source=source,
                    original_filename=original_filename,
                    analysis_result=analysis_result,
                    model_name="yolov8n-seg",
                )
                st.success("Результат сохранён в историю.")

    with tab_history:
        st.subheader("История запросов")

        history = load_history()
        if not history:
            st.info("История пока пуста.")
        else:
            df_hist = pd.DataFrame(history)
            st.dataframe(df_hist)

            if st.button("Сгенерировать PDF-отчёт"):
                try:
                    with st.spinner("Генерация отчёта..."):
                        pdf_path = generate_pdf_report()
                    st.success("Отчёт сгенерирован.")

                    with open(pdf_path, "rb") as f:
                        st.download_button(
                            label="Скачать PDF-отчёт",
                            data=f,
                            file_name=Path(pdf_path).name,
                            mime="application/pdf",
                        )
                except ValueError as e:
                    st.error(str(e))


if __name__ == "__main__":
    main()
    