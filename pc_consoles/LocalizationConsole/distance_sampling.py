"""Manual, local-only sample collection; never sends chassis commands."""
import csv
import math
import os
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QComboBox, QDialog, QDoubleSpinBox, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QVBoxLayout)


def sample_path():
    return Path.home() / 'Documents' / 'RDKVisionConsole' / 'distance_samples.csv'


FIELDS = ['time', 'rdk_host', 'class_name', 'orientation', 'distance_mm', 'reference',
          'notes', 'image_width', 'image_height', 'x1', 'y1', 'x2', 'y2',
          'bottom_percent', 'inference_sequence']


def save_sample(path, sample):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open('a', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(sample)


class DistanceSampleDialog(QDialog):
    def __init__(self, provider, parent=None):
        super().__init__(parent)
        self.provider = provider
        self.setWindowTitle('单目距离采样')
        self.resize(520, 340)
        layout = QVBoxLayout(self)
        description = QLabel('选择监视目标并保持实时检测，输入实测距离后记录一帧。采样不控制小车。')
        description.setWordWrap(True)
        layout.addWidget(description)
        form = QFormLayout()
        self.distance = QDoubleSpinBox()
        self.distance.setRange(0, 10000)
        self.distance.setDecimals(1)
        self.distance.setSuffix(' mm')
        self.distance.setSpecialValueText('请填写实测距离')
        form.addRow('实测距离', self.distance)
        self.orientation = QComboBox()
        self.orientation.addItems(['未选择', '横放', '竖放', '其他'])
        form.addRow('物块摆放', self.orientation)
        self.reference = QLineEdit()
        self.reference.setPlaceholderText('例如：车头前缘到物块近侧')
        form.addRow('测量起止点', self.reference)
        self.notes = QLineEdit()
        self.notes.setPlaceholderText('相机高度、角度、型号等（可选）')
        form.addRow('备注', self.notes)
        layout.addLayout(form)
        self.message = QLabel('等待记录；请先在主界面选择目标。')
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        self.path_label = QLabel(f'保存到：{sample_path()}')
        self.path_label.setWordWrap(True)
        layout.addWidget(self.path_label)
        buttons = QHBoxLayout()
        record = QPushButton('记录当前一帧')
        record.clicked.connect(self.record)
        buttons.addWidget(record)
        folder = QPushButton('打开采样目录')
        folder.clicked.connect(self.open_folder)
        buttons.addWidget(folder)
        close = QPushButton('关闭')
        close.clicked.connect(self.accept)
        buttons.addWidget(close)
        layout.addLayout(buttons)

    def open_folder(self):
        try:
            sample_path().parent.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(sample_path().parent)))
        except OSError as exc:
            self.message.setText(f'无法打开目录：{exc}')

    def record(self):
        observation = self.provider()
        if not observation:
            self.message.setText('没有新鲜的已锁定目标，请检查 YOLO、目标选择和连接。')
            return
        distance = self.distance.value()
        if distance <= 0 or self.orientation.currentIndex() == 0 or not self.reference.text().strip():
            self.message.setText('请填写大于 0 的距离、物块摆放和测量起止点。')
            return
        box = observation['box']
        width, height = observation['width'], observation['height']
        row = {'time': datetime.now().astimezone().isoformat(timespec='seconds'),
               'rdk_host': observation['host'], 'class_name': observation['class_name'],
               'orientation': self.orientation.currentText(), 'distance_mm': distance,
               'reference': self.reference.text().strip(), 'notes': self.notes.text().strip(),
               'image_width': width, 'image_height': height,
               'x1': round(box[0]*width, 2), 'y1': round(box[1]*height, 2),
               'x2': round(box[2]*width, 2), 'y2': round(box[3]*height, 2),
               'bottom_percent': round(box[3]*100, 3), 'inference_sequence': observation['sequence']}
        try:
            save_sample(sample_path(), row)
            self.message.setText(f"已记录 {row['class_name']}：{distance:g} mm，下沿 {row['bottom_percent']:.1f}%。")
        except (OSError, ValueError, PermissionError) as exc:
            self.message.setText(f'保存失败：{exc}')
