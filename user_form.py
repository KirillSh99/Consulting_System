import sys
from model_MLP import ConsultingMLP
from PyQt5 import QtWidgets, QtCore, QtGui
from functools import lru_cache


class MedicalForm(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.main_layout = QtWidgets.QVBoxLayout(self)

        self.scroll = QtWidgets.QScrollArea()
        self.scroll_content = QtWidgets.QWidget()
        self.scroll_layout = QtWidgets.QVBoxLayout(self.scroll_content)

        self.questions_data = [
            ("1. Что для вас приоритет при управлении проектом?",
             ["A. Контроль дисциплины и выполнение плана любой ценой.",
              "B. Создание креативной атмосферы и вовлечение команды.",
              "C. Своевременное документальное оформление каждого этапа."]),
            ("2. Как вы поступите, если сотрудник нарушил регламент?",
             ["A. Применю дисциплинарное взыскание согласно полномочиям.",
              "B. Проведу беседу о том, как это влияет на имидж компании.",
              "C. Составлю акт о нарушении и подошью в личное дело."]),
            ("3. Ваш подход к совещаниям:",
             ["A. Диктую задачи, ставлю сроки и требую отчетности.",
              "B. Организую мозговой штурм для поиска новых идей.",
              "C. Веду подробный протокол и фиксирую входящую почту."]),
            ("4. Как привлечь внимание клиента к новому продукту?",
             ["A. Приказать отделу продаж удвоить количество звонков.",
              "B. Разработать вирусную рекламу и яркое торговое предложение.",
              "C. Тщательно подготовить сопроводительную документацию."]),
            ("5. Какая работа для вас наиболее интересна?",
             ["A. Распределение обязанностей и принятие решений.",
              "B. Изучение рынка, конкурентов и трендов.",
              "C. Систематизация архива и ведение реестров."]),
            ("6. Что вы сделаете, если задача невыполнима в срок?",
             ["A. Заставлю подчиненных работать сверхурочно.",
              "B. Найду нестандартный способ «срезать углы» ради охвата.",
              "C. Официально запрошу перенос срока служебной запиской."]),
            ("7. Как должен выглядеть идеальный отчет?",
             ["A. Краткие выводы о достигнутых показателях и прибыли.",
              "B. Красивая презентация с графиками и кейсами.",
              "C. Опись документов, подшитая строго по хронологии."]),
            ("8. На столе скопилась гора бумаг. Ваши действия?",
             ["A. Делегирую разбор бумаг секретарю или помощнику.",
              "B. Отберу только те, что нужны для вдохновения и идей.",
              "C. Рассортирую всё по папкам, пронумерую и промаркирую."]),
            ("9. Что важнее всего в официальном письме?",
             ["A. Указание конкретных требований к исполнителю.",
              "B. Эмоциональный отклик и цепляющий заголовок.",
              "C. Соблюдение правил оформления и всех реквизитов."])
        ]

        self.combos = []

        for quest_text, answers in self.questions_data:
            label = QtWidgets.QLabel(quest_text)
            label.setWordWrap(True)
            self.scroll_layout.addWidget(label)

            combo = QtWidgets.QComboBox()
            combo.addItems(answers)
            self.scroll_layout.addWidget(combo)
            self.combos.append(combo)

        self.scroll.setWidget(self.scroll_content)
        self.scroll.setWidgetResizable(True)
        self.main_layout.addWidget(self.scroll)

        self.resultLabel = QtWidgets.QLabel("Ожидание расчета...")
        self.resultLabel.setAlignment(QtCore.Qt.AlignCenter)
        self.main_layout.addWidget(self.resultLabel)

        self.calculateButton = QtWidgets.QPushButton("Определить профпригодность")
        self.main_layout.addWidget(self.calculateButton)

        self.calculateButton.clicked.connect(self.predict_state)

    @QtCore.pyqtSlot()
    def predict_state(self):
        feature_vector = []
        for combo in self.combos:
            feature_vector.append(combo.currentIndex())

        model = ConsultingMLP(feature_vector)
        y_pred = model.get_result()

        result_text = (
            f"Начальник отдела: {y_pred[0]:.1f}%  "
            f"Менеджер по маркетингу: {y_pred[1]:.1f}%  "
            f"Делопроизводитель: {y_pred[2]:.1f}%"
        )

        self.resultLabel.setText(result_text)

    @lru_cache(maxsize=None)
    def maps(self):
        desktop = QtWidgets.QApplication.desktop()
        x = (desktop.width() - self.width()) // 2
        y = (desktop.height() - self.height()) // 2
        self.move(x, y)


if __name__ == '__main__':
    app = QtWidgets. QApplication(sys. argv)
    window = MedicalForm()

    ico = QtGui. QIcon("images.jpg")
    window. setWindowIcon(ico)
    app. setWindowIcon(ico)

    oImage = QtGui.QImage("fone.jpg")
    sImage = oImage.scaled(QtCore.QSize(800, 610))
    palette = QtGui.QPalette()
    palette.setBrush(QtGui.QPalette.Window, QtGui.QBrush(sImage))
    window.setPalette(palette)

    window.resize(600, 650)
    window. setWindowTitle('Consulting System')
    window.maps()

    window. show()
    sys. exit(app. exec_())
