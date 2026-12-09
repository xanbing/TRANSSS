import sys


def main() -> int:
    if sys.platform != "win32":
        print("TRANSSS 需要 Windows 10 或 Windows 11。", file=sys.stderr)
        return 1

    from PySide6.QtWidgets import QApplication

    from .app import MainWindow

    application = QApplication(sys.argv)
    application.setApplicationName("TRANSSS")
    application.setApplicationVersion("1.9.1")
    window = MainWindow()
    window.show()
    return application.exec()


if __name__ == "__main__":
    sys.exit(main())
