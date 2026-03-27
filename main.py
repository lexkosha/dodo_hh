#!/usr/bin/env python3
"""
Прототип системы детекции уборки столиков по видео.
Использует YOLOv8n для детекции людей и анализирует события для выбранного столика.

Архитектура (OSI-подобный подход):
    - Data Layer: работа с видео, ROI, DataFrame
    - Detection Layer: детекция людей (YOLOv8n)
    - Business Logic Layer: определение состояний столика
    - Presentation Layer: визуализация, сохранение результата
"""

import argparse
import sys
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import Optional

import cv2
import pandas as pd
from ultralytics import YOLO


# =============================================================================
# DATA LAYER
# =============================================================================

@dataclass
class ROI:
    """Region of Interest - зона столика."""
    x: int
    y: int
    w: int
    h: int

    def contains_point(self, px: int, py: int) -> bool:
        """Проверяет, принадлежит ли точка зоне ROI."""
        return (self.x <= px <= self.x + self.w and
                self.y <= py <= self.y + self.h)

    def to_tuple(self) -> tuple[int, int, int, int]:
        """Возвращает кортеж (x, y, w, h) для OpenCV."""
        return (self.x, self.y, self.w, self.h)


@dataclass
class Event:
    """Событие состояния столика."""
    frame_number: int
    timestamp: float  # секунды
    event_type: str   # EMPTY, OCCUPIED, APPROACH
    people_count: int


class TableState(Enum):
    """Состояния столика."""
    EMPTY = auto()      # Людей нет
    OCCUPIED = auto()   # Есть люди
    APPROACH = auto()   # Только что подошли (переход из EMPTY в OCCUPIED)


# =============================================================================
# DETECTION LAYER
# =============================================================================

class PeopleDetector:
    """Детектор людей на основе YOLOv8n."""

    # Классы COCO dataset, индекс 0 = 'person'
    PERSON_CLASS_ID = 0

    def __init__(self, model_name: str = "yolov8n.pt", confidence_threshold: float = 0.5):
        """
        Инициализация детектора.

        Args:
            model_name: Название модели YOLO
            confidence_threshold: Порог уверенности детекции
        """
        self.model = YOLO(model_name)
        self.confidence_threshold = confidence_threshold

    def detect_in_roi(self, frame: cv2.Mat, roi: ROI) -> list[tuple[int, int, int, int]]:
        """
        Детектирует людей в зоне ROI.

        Args:
            frame: Кадр видео
            roi: Зона интереса

        Returns:
            Список bounding box'ов людей в формате (x1, y1, x2, y2)
        """
        # Детекция на всем кадре
        results = self.model(frame, verbose=False, conf=self.confidence_threshold)
        result = results[0]

        people_boxes = []

        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()  # (x1, y1, x2, y2)
            classes = result.boxes.cls.cpu().numpy()

            for box, cls_id in zip(boxes, classes):
                if int(cls_id) == self.PERSON_CLASS_ID:
                    x1, y1, x2, y2 = map(int, box)

                    # Проверяем, пересекается ли бокс с ROI
                    # Человек считается в зоне, если центр его бокса внутри ROI
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2

                    if roi.contains_point(center_x, center_y):
                        people_boxes.append((x1, y1, x2, y2))

        return people_boxes


# =============================================================================
# BUSINESS LOGIC LAYER
# =============================================================================

class TableStateMachine:
    """
    Машина состояний для отслеживания состояния столика.

    Состояния:
        - EMPTY: стол пустой
        - OCCUPIED: стол занят
        - APPROACH: событие подхода (переход EMPTY -> OCCUPIED)
    """

    def __init__(self):
        self.current_state = TableState.EMPTY
        self.events: list[Event] = []

    def process_frame(self, frame_number: int, fps: float, people_count: int) -> Optional[Event]:
        """
        Обрабатывает кадр и обновляет состояние.

        Args:
            frame_number: Номер кадра
            fps: FPS видео
            people_count: Количество людей в зоне ROI

        Returns:
            Event если произошло изменение состояния, иначе None
        """
        timestamp = frame_number / fps if fps > 0 else 0.0
        old_state = self.current_state
        event = None

        if people_count == 0:
            self.current_state = TableState.EMPTY
        else:
            if old_state == TableState.EMPTY:
                # Переход из EMPTY в OCCUPIED = APPROACH
                self.current_state = TableState.APPROACH
                event = Event(frame_number, timestamp, "APPROACH", people_count)
            else:
                self.current_state = TableState.OCCUPIED
                event = Event(frame_number, timestamp, "OCCUPIED", people_count)

        if self.current_state == TableState.EMPTY and old_state != TableState.EMPTY:
            # Зафиксируем событие освобождения стола
            event = Event(frame_number, timestamp, "EMPTY", 0)

        if event:
            self.events.append(event)

        return event

    def get_current_state(self) -> TableState:
        """Возвращает текущее состояние."""
        return self.current_state

    def calculate_average_delay(self) -> Optional[float]:
        """
        Вычисляет среднее время между уходом гостя (EMPTY) и подходом следующего (APPROACH).

        Returns:
            Среднее время в секундах или None если нет данных
        """
        delays = []

        for i, event in enumerate(self.events):
            if event.event_type == "EMPTY":
                # Ищем следующий APPROACH после этого EMPTY
                for j in range(i + 1, len(self.events)):
                    if self.events[j].event_type == "APPROACH":
                        delay = self.events[j].timestamp - event.timestamp
                        if delay > 0:  # Только положительные задержки
                            delays.append(delay)
                        break

        return sum(delays) / len(delays) if delays else None

    def to_dataframe(self) -> pd.DataFrame:
        """Конвертирует события в DataFrame."""
        if not self.events:
            return pd.DataFrame(columns=["frame_number", "timestamp", "event_type", "people_count"])

        data = [
            {
                "frame_number": e.frame_number,
                "timestamp": round(e.timestamp, 2),
                "event_type": e.event_type,
                "people_count": e.people_count
            }
            for e in self.events
        ]
        return pd.DataFrame(data)


# =============================================================================
# PRESENTATION LAYER
# =============================================================================

class VideoProcessor:
    """Обработчик видео: чтение, обработка, визуализация, сохранение."""

    # Цвета для BGR (OpenCV)
    COLOR_EMPTY = (0, 255, 0)      # Зеленый
    COLOR_OCCUPIED = (0, 0, 255)   # Красный
    COLOR_ROI = (255, 255, 0)      # Циан

    def __init__(self, video_path: str, roi: Optional[ROI] = None):
        """
        Инициализация процессора.

        Args:
            video_path: Путь к видеофайлу
            roi: Зона интереса (столик). Если None, будет запрошен выбор
        """
        self.video_path = Path(video_path)
        self.roi = roi
        self.cap: Optional[cv2.VideoCapture] = None

    def _select_roi_interactive(self, frame: cv2.Mat) -> ROI:
        """Интерактивный выбор ROI через OpenCV."""
        print("\n=== Выбор зоны столика ===")
        print("Нарисуйте прямоугольник вокруг столика и нажмите ENTER")
        print("Для отмены нажмите 'c' или ESC")

        roi_frame = frame.copy()
        x, y, w, h = cv2.selectROI("Выберите зону столика", roi_frame, fromCenter=False, showCrosshair=True)

        cv2.destroyWindow("Выберите зону столика")

        if w == 0 or h == 0:
            raise ValueError("ROI не выбран. Завершение программы.")

        return ROI(x, y, w, h)

    def _draw_roi(self, frame: cv2.Mat, state: TableState) -> cv2.Mat:
        """Рисует ROI и информацию на кадре."""
        result = frame.copy()

        # Выбор цвета в зависимости от состояния
        color = self.COLOR_EMPTY if state == TableState.EMPTY else self.COLOR_OCCUPIED

        # Рисуем bounding box ROI
        x, y, w, h = self.roi.to_tuple()
        cv2.rectangle(result, (x, y), (x + w, y + h), color, 3)

        # Подпись состояния
        state_text = f"State: {state.name}"
        cv2.putText(result, state_text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Легенда в углу
        legend_y = 30
        cv2.putText(result, "Legend:", (10, legend_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.rectangle(result, (10, legend_y + 5), (30, legend_y + 25), self.COLOR_EMPTY, -1)
        cv2.putText(result, "- Empty", (35, legend_y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.rectangle(result, (10, legend_y + 30), (30, legend_y + 50), self.COLOR_OCCUPIED, -1)
        cv2.putText(result, "- Occupied", (35, legend_y + 47),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return result

    def process(self, output_path: str, detector: PeopleDetector, max_frames: Optional[int] = None) -> TableStateMachine:
        """
        Обрабатывает видео и сохраняет результат.

        Args:
            output_path: Путь для сохранения выходного видео
            detector: Детектор людей
            max_frames: Максимальное количество кадров (None = без ограничений)

        Returns:
            TableStateMachine с историей событий
        """
        self.cap = cv2.VideoCapture(str(self.video_path))

        if not self.cap.isOpened():
            raise IOError(f"Не удалось открыть видео: {self.video_path}")

        # Параметры видео
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"\n=== Параметры видео ===")
        print(f"Разрешение: {width}x{height}")
        print(f"FPS: {fps:.2f}")
        print(f"Всего кадров: {total_frames}")
        print(f"Длительность: {total_frames / fps:.2f} сек")

        # Если ROI не задан, выбираем интерактивно на первом кадре
        ret, first_frame = self.cap.read()
        if not ret:
            raise IOError("Не удалось прочитать первый кадр")

        if self.roi is None:
            self.roi = self._select_roi_interactive(first_frame)

        print(f"\n=== Зона столика ===")
        print(f"Координаты: x={self.roi.x}, y={self.roi.y}, w={self.roi.w}, h={self.roi.h}")

        # Возвращаемся на начало
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # Инициализация машины состояний
        state_machine = TableStateMachine()

        # Кодек для сохранения видео
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        if not out.isOpened():
            raise IOError("Не удалось создать VideoWriter")

        print(f"\n=== Обработка видео ===")

        frame_number = 0
        processed = 0

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame_number += 1

            # Проверка ограничения кадров
            if max_frames is not None and processed >= max_frames:
                print(f"Достигнуто ограничение кадров: {max_frames}")
                break

            # Детекция людей в ROI
            people_boxes = detector.detect_in_roi(frame, self.roi)
            people_count = len(people_boxes)

            # Обновление состояния
            state_machine.process_frame(frame_number, fps, people_count)
            current_state = state_machine.get_current_state()

            # Визуализация
            result_frame = self._draw_roi(frame, current_state)

            # Рисуем bounding box'ы людей в ROI
            for x1, y1, x2, y2 in people_boxes:
                cv2.rectangle(result_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(result_frame, f"Person", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            # Счетчик людей
            cv2.putText(result_frame, f"People in zone: {people_count}",
                        (width - 200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Номер кадра
            cv2.putText(result_frame, f"Frame: {frame_number}/{total_frames}",
                        (10, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # Сохранение кадра
            out.write(result_frame)

            processed += 1
            if processed % 100 == 0:
                print(f"Обработано кадров: {processed}/{total_frames} ({processed / total_frames * 100:.1f}%)")

        # Завершение
        self.cap.release()
        out.release()

        print(f"\n=== Обработка завершена ===")
        print(f"Всего обработано кадров: {processed}")
        print(f"Всего событий: {len(state_machine.events)}")

        return state_machine


# =============================================================================
# MAIN
# =============================================================================

def parse_args() -> argparse.Namespace:
    """Парсинг аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Прототип системы детекции уборки столиков по видео",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
    python main.py --video video1.mp4
    python main.py --video video1.mp4 --output result.mp4
    python main.py --video video1.mp4 --roi 100,100,200,150
        """
    )

    parser.add_argument(
        "--video", "-v",
        type=str,
        required=True,
        help="Путь к видеофайлу"
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        default="output.mp4",
        help="Путь для сохранения выходного видео (по умолчанию: output.mp4)"
    )

    parser.add_argument(
        "--roi", "-r",
        type=str,
        default=None,
        help="Координаты ROI в формате x,y,w,h (например: 100,100,200,150). "
             "Если не указано, будет запрошен интерактивный выбор."
    )

    parser.add_argument(
        "--confidence", "-c",
        type=float,
        default=0.5,
        help="Порог уверенности детекции YOLO (по умолчанию: 0.5)"
    )

    parser.add_argument(
        "--model", "-m",
        type=str,
        default="yolov8n.pt",
        help="Модель YOLO (по умолчанию: yolov8n.pt)"
    )

    parser.add_argument(
        "--max-frames", "-mf",
        type=int,
        default=None,
        help="Максимальное количество кадров для обработки (для быстрого теста)"
    )

    return parser.parse_args()


def parse_roi(roi_str: str) -> ROI:
    """Парсит строку ROI в формате x,y,w,h."""
    try:
        parts = list(map(int, roi_str.split(',')))
        if len(parts) != 4:
            raise ValueError("ROI должен содержать 4 значения: x,y,w,h")
        return ROI(*parts)
    except Exception as e:
        raise ValueError(f"Неверный формат ROI: {roi_str}. Ошибка: {e}")


def main():
    """Точка входа."""
    args = parse_args()

    # Проверка существования видео
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Ошибка: Видеофайл не найден: {video_path}")
        sys.exit(1)

    # Парсинг ROI если указан
    roi = None
    if args.roi:
        roi = parse_roi(args.roi)
        print(f"ROI задан вручную: x={roi.x}, y={roi.y}, w={roi.w}, h={roi.h}")

    try:
        # Инициализация компонентов
        print("=== Инициализация детектора ===")
        detector = PeopleDetector(
            model_name=args.model,
            confidence_threshold=args.confidence
        )
        print(f"Модель: {args.model}")
        print(f"Порог уверенности: {args.confidence}")

        print("\n=== Инициализация процессора видео ===")
        processor = VideoProcessor(video_path, roi)

        # Обработка видео
        state_machine = processor.process(args.output, detector, args.max_frames)

        # Вывод статистики
        print("\n" + "=" * 50)
        print("=== СТАТИСТИКА СОБЫТИЙ ===")
        print("=" * 50)

        df = state_machine.to_dataframe()
        print("\nТаблица событий:")
        print(df.to_string(index=False))

        # Сохранение DataFrame в CSV
        csv_path = Path(args.output).with_suffix('.csv')
        df.to_csv(csv_path, index=False)
        print(f"\nСобытия сохранены в: {csv_path}")

        # Расчет средней задержки
        avg_delay = state_machine.calculate_average_delay()

        print("\n" + "-" * 50)
        print("АНАЛИТИКА:")
        if avg_delay is not None:
            print(f"Среднее время между уходом и подходом следующего: {avg_delay:.2f} сек")
        else:
            print("Недостаточно данных для расчета средней задержки")
            print("(нужны как минимум одна пара событий: EMPTY -> APPROACH)")

        # Сохранение отчета
        report_path = Path(args.output).with_suffix('.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("ОТЧЕТ ПО АНАЛИЗУ ВИДЕО\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Видео: {video_path}\n")
            f.write(f"Выходное видео: {args.output}\n")
            f.write(f"ROI: x={processor.roi.x}, y={processor.roi.y}, w={processor.roi.w}, h={processor.roi.h}\n\n")
            f.write("СОБЫТИЯ:\n")
            f.write(df.to_string(index=False) + "\n\n")
            f.write("-" * 50 + "\n")
            f.write(f"Среднее время задержки: {avg_delay:.2f} сек\n" if avg_delay else "Среднее время задержки: N/A\n")

        print(f"Отчет сохранен в: {report_path}")
        print("\n" + "=" * 50)
        print(f"Результат сохранен в: {args.output}")
        print("=" * 50)

    except Exception as e:
        print(f"\nОшибка: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
