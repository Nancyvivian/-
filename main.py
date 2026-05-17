import sys
from PyQt5.QtWidgets import QApplication,QMainWindow
from PyQt5 import uic


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        #加载ui文件
        uic.loadUi("main.ui",self)

        #绑定按钮事件
        self.btn_load.clicked.connect(
            self.load_image
        )

        self.btn_detect.clicked.connect(
            self.detect
        )

        self.btn_exit.clicked.connect(
            self.close
        )


    def load_image(self):
        print("导入图片")


    def detect(self):
        print("开始检测")


if __name__=="__main__":

    app=QApplication(sys.argv)

    window=MainWindow()

    window.show()

    sys.exit(app.exec_())