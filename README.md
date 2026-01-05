交通标志检测识别系统

Python项目：基于YOLOv5的交通识别系统
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/89f8e8e5cd5849c8ad516705f44ea457.png)


支持图片检测、视频检测、调用摄像头检测

《基于YOLOv5的交通检测与识别系统》
交通信号标志识别软件用于交通信号标志的检测和识别，利用计算机视觉和深度学习技术，智能识别交通标志并可视化记录，在自动驾驶和辅助驾驶等多个领域有非常广泛的应用。

本项目功能：
在界面中选择各种图片，可以是自己在路边拍摄的图片，可以选择视频，可以调用摄像头，进行交通标志识别，检测速度快，检测精度高。提供完整的Python代码和使用教程，适合新手入门的朋友参考。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/74c1e9eb6b33433080cd9db6ff3d0f19.png)


内容包括：
1.完整的项目程序源文件
2.训练好的数据集（TT100K，已转YOLO格式）
3.训练好的权重文件及训练日志
4.使用说明（环境部署和配置文档）
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d9aee0e859cc4a6caf0c424f3abe4f07.png)

配好环境直接运行。主要代码都写了注释，注释量极高。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/134e3616968145d8ae9c988d7986303a.png)
主程序文件

```bash
import sys
import os
import time
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QMessageBox, QTableWidgetItem
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer
import cv2
import numpy as np
from ultralytics import YOLO
from ui_mainwindow import Ui_MainWindow

class MainWindow(QMainWindow, Ui_MainWindow):
    def __init__(self):
        super(MainWindow, self).__init__()
        self.setupUi(self)
        
        # 初始化YOLOv5模型
        self.model = YOLO('best.pt')
        
        # 设置类别名称
        self.class_names = [
            "speed limit 10", "speed limit 15", "speed limit 20", "speed limit 25",
            "speed limit 30", "speed limit 35", "speed limit 40", "speed limit 45",
            "speed limit 50", "speed limit 55", "speed limit 60", "speed limit 65",
            "speed limit 70", "speed limit 75", "speed limit 80", "restriction ends 80",
            "speed limit 85", "speed limit 90", "speed limit 100", "speed limit 110",
            "speed limit 120", "no overtaking", "no overtaking by trucks", "priority next intersection",
            "priority road", "give way", "stop", "no vehicles", "vehicles only", "trucks only / no entry other vehicles",
            "no entry", "general caution", "dangerous curve left", "dangerous curve right",
            "double curve", "bumpy road", "slippery road", "road narrows on the right", "road work",
            "traffic signals", "pedestrians", "children crossing", "bicycles crossing", "beware of ice/snow",
            "wild animals crossing", "end all restrictions", "turn right ahead", "turn left ahead",
            "ahead only", "go straight or right", "go straight or left", "keep right", "keep left",
            "roundabout mandatory", "end of no overtaking", "end of no overtaking by trucks"
        ]
        
        # 连接按钮信号槽
        self.pushButton_select_image.clicked.connect(self.select_image)
        self.pushButton_select_folder.clicked.connect(self.select_folder)
        self.pushButton_select_video.clicked.connect(self.select_video)
        self.pushButton_start_camera.clicked.connect(self.start_camera)
        self.pushButton_stop_camera.clicked.connect(self.stop_camera)
        self.pushButton_save_results.clicked.connect(self.save_results)
        
        # 初始化定时器
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        
        # 初始化变量
        self.image_path = None
        self.video_path = None
        self.folder_path = None
        self.cap = None
        self.results = []

    def select_image(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.jpg *.jpeg *.png);;All Files (*)", options=options)
        if file_path:
            self.image_path = file_path
            self.process_image(file_path)

    def process_image(self, image_path):
        frame = cv2.imread(image_path)
        results = self.model(frame)
        annotated_frame = self.draw_annotations(frame, results)
        self.display_image(annotated_frame)
        self.results.append((image_path, annotated_frame))

    def select_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self, "选择文件夹")
        if folder_path:
            self.folder_path = folder_path
            self.batch_process_images(folder_path)

    def batch_process_images(self, folder_path):
        image_files = [f for f in os.listdir(folder_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
        for image_file in image_files:
            image_path = os.path.join(folder_path, image_file)
            frame = cv2.imread(image_path)
            results = self.model(frame)
            annotated_frame = self.draw_annotations(frame, results)
            self.display_image(annotated_frame)
            self.results.append((image_path, annotated_frame))
            time.sleep(0.1)  # 控制处理速度

    def select_video(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Videos (*.mp4 *.avi);;All Files (*)", options=options)
        if file_path:
            self.video_path = file_path
            self.process_video(file_path)

    def process_video(self, video_path):
        self.cap = cv2.VideoCapture(video_path)
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            results = self.model(frame)
            annotated_frame = self.draw_annotations(frame, results)
            self.display_image(annotated_frame)
            self.results.append((video_path, annotated_frame))
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        self.cap.release()

    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        self.timer.start(30)

    def stop_camera(self):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.label_display.clear()

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return
        results = self.model(frame)
        annotated_frame = self.draw_annotations(frame, results)
        self.display_image(annotated_frame)
        self.results.append(('camera', annotated_frame))

    def draw_annotations(self, frame, results):
        for result in results:
            boxes = result.boxes.cpu().numpy()
            for box in boxes:
                r = box.xyxy[0].astype(int)
                cls = int(box.cls[0])
                conf = box.conf[0]
                
                label = f"{self.class_names[cls]} {conf:.2f}"
                color = (0, 255, 0)
                cv2.rectangle(frame, (r[0], r[1]), (r[2], r[3]), color, 2)
                cv2.putText(frame, label, (r[0], r[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        return frame

    def display_image(self, frame):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        self.label_display.setPixmap(pixmap.scaled(self.label_display.width(), self.label_display.height()))

    def save_results(self):
        if not self.results:
            QMessageBox.warning(self, "警告", "没有检测结果可供保存")
            return
        
        options = QFileDialog.Options()
        dir_path = QFileDialog.getExistingDirectory(self, "选择保存路径", options=options)
        if dir_path:
            for idx, (source, frame) in enumerate(self.results):
                filename = f"result_{idx}.jpg"
                save_path = os.path.join(dir_path, filename)
                cv2.imwrite(save_path, frame)
            QMessageBox.information(self, "成功", "检测结果已保存")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())




```
你希望构建一个基于YOLOv5的交通标志检测识别系统，并且项目已经包含训练好的数据集、权重文件和详细的使用说明。以下是完整的项目介绍和代码实现。

### 项目介绍

#### 系统概述
- **软件**: PyCharm + Anaconda
- **环境**: Python=3.9, opencv-python, PyQt5, torch==1.9
- **功能**:
  - 支持图片检测。
  - 支持视频检测。
  - 支持调用摄像头进行实时检测。
  - 提供详细的注释和使用说明。
- **交通标志种类**:
  - 根据TT100K数据集中的类别（具体类别可以根据实际情况调整）。

#### 文件结构
```
traffic_sign_detection/
├── main.py
├── ui_mainwindow.ui
├── ui_mainwindow.py
├── resources.qrc
├── resources_rc.py
├── test_images/
│   ├── image1.jpeg
│   ├── image2.jpeg
│   └── ...
├── test_videos/
│   ├── video1.mp4
│   ├── video2.avi
│   └── ...
├── best.pt
├── tt100k_data.yaml
└── requirements.txt
```

### 安装依赖项

首先，确保你已经安装了所有必要的依赖项。你可以通过以下命令安装：

```bash
pip install -r requirements.txt
```

`requirements.txt` 内容如下：
```
opencv-python
PyQt5
torch==1.9
ultralytics
```

### 主程序文件 (`main.py`)



### UI界面源文件 (`ui_mainwindow.ui` 和 `resources.qrc`)

假设你已经有了 `ui_mainwindow.ui` 和 `resources.qrc` 文件，可以通过以下命令将其转换为 `.py` 文件：

```bash
pyuic5 ui_mainwindow.ui -o ui_mainwindow.py
pyrcc5 resources.qrc -o resources_rc.py
```

#### `ui_mainwindow.ui` 示例
这是一个简单的UI设计示例，包含以下几个部分：
- 图像/视频显示区域 (`QLabel`)
- 按钮 (`QPushButton`)：选择图片、选择文件夹、选择视频、开始摄像头、停止摄像头、保存结果
- 表格 (`QTableWidget`)：显示检测结果详情

你可以使用 Qt Designer 创建这个界面，并保存为 `ui_mainwindow.ui`。

#### `resources.qrc` 示例
这是一个资源文件，包含图标和其他资源。

```xml
<RCC>
    <qresource prefix="/">
        <file>icons/icon.png</file>
    </qresource>
</RCC>
```

### 测试图片、视频文件

将测试图片和视频文件放在 `test_images` 和 `test_videos` 文件夹中。

### 训练好的数据集 (`tt100k_data.yaml`)

假设你已经有训练好的数据集配置文件 `tt100k_data.yaml`，内容如下：

```yaml
train: ./datasets/tt100k/train/images
val: ./datasets/tt100k/val/images
test: ./datasets/tt100k/test/images
nc: 43  # 类别数量
names: ['speed limit 10', 'speed limit 15', 'speed limit 20', 'speed limit 25',
        'speed limit 30', 'speed limit 35', 'speed limit 40', 'speed limit 45',
        'speed limit 50', 'speed limit 55', 'speed limit 60', 'speed limit 65',
        'speed limit 70', 'speed limit 75', 'speed limit 80', 'restriction ends 80',
        'speed limit 85', 'speed limit 90', 'speed limit 100', 'speed limit 110',
        'speed limit 120', 'no overtaking', 'no overtaking by trucks', 'priority next intersection',
        'priority road', 'give way', 'stop', 'no vehicles', 'vehicles only', 'trucks only / no entry other vehicles',
        'no entry', 'general caution', 'dangerous curve left', 'dangerous curve right',
        'double curve', 'bumpy road', 'slippery road', 'road narrows on the right', 'road work',
        'traffic signals', 'pedestrians', 'children crossing', 'bicycles crossing', 'beware of ice/snow',
        'wild animals crossing', 'end all restrictions', 'turn right ahead', 'turn left ahead',
        'ahead only', 'go straight or right', 'go straight or left', 'keep right', 'keep left',
        'roundabout mandatory', 'end of no overtaking', 'end of no overtaking by trucks']
```

### 训练好的权重文件 (`best.pt`)

确保 `best.pt` 文件在项目的根目录下。

### 使用说明

#### 环境部署和配置文档

1. **安装Anaconda**：
   - 下载并安装 Anaconda：https://www.anaconda.com/products/distribution

2. **创建虚拟环境**：
   ```bash
   conda create -n traffic_sign_env python=3.9
   conda activate traffic_sign_env
   ```

3. **安装依赖项**：
   ```bash
   pip install -r requirements.txt
   ```

4. **运行主程序**：
   ```bash
   python main.py
   ```

#### 操作界面

- **选择图片**：
  - 点击“选择图片”按钮，选择一张或多张图片进行检测。
  
- **选择文件夹**：
  - 点击“选择文件夹”按钮，选择一个包含多张图片的文件夹进行批量检测。
  
- **选择视频**：
  - 点击“选择视频”按钮，选择一个视频文件进行检测。
  
- **调用摄像头**：
  - 点击“开始摄像头”按钮，使用默认摄像头进行实时检测。
  - 点击“停止摄像头”按钮，停止摄像头检测。
  
- **保存结果**：
  - 点击“保存结果”按钮，选择保存路径，将检测结果显示的图片保存到指定文件夹。

### 结果展示

你可以通过以下方式查看演示视频：
- 请求你提供的演示视频链接或文件。



### 总结

以上是完整的基于YOLOv5的交通标志检测识别系统的项目介绍和代码实现。该项目支持图片检测、视频检测和调用摄像头进行实时检测，并提供了详细的注释和使用说明。希望这些详细的信息和代码能够帮助你顺利实施和优化你的交通标志检测识别系统。
