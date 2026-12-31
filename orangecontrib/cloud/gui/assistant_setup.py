"""The page of the assistant's panel for the user's Anthropic API key and the choice of Claude
model: the first thing that the panel shows, and later its settings."""

from __future__ import annotations

from AnyQt.QtCore import QEvent, Qt
from AnyQt.QtCore import pyqtSlot as Slot
from AnyQt.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QWidget,
)

from orangecontrib.cloud.client.claude import MODELS
from orangecontrib.cloud.client.claude_key import tidy_key
from orangecontrib.cloud.gui.assistant_account import ClaudeAccount
from orangecontrib.cloud.gui.assistant_parts import SecretField, TextPage, shows_errors
from orangecontrib.cloud.gui.assistant_style import error_color

__all__ = ["WHAT_IS_SENT", "WHAT_IS_SENT_TITLE", "SetupPage"]

KEYS_URL = "https://platform.claude.com/keys/api-keys"
LIMITS_URL = "https://platform.claude.com/spending/spend-limits"

#: What leaves the computer, where it goes and who pays. The panel shows it here and before
#: the first message. The help page and the README have the long version.
WHAT_IS_SENT_TITLE = "What is sent"
WHAT_IS_SENT = (
    "Each message goes to Anthropic, with the conversation so far, the list of widgets in your "
    "toolbox, and the widgets and links on the canvas. Not sent, unless you write them in a "
    "message: your data, its column and file names, and the titles and settings of your widgets. "
    'Anthropic bills you for each message. The "?" below opens the help, which also says what '
    "Anthropic keeps."
)

FIRST_TITLE, LATER_TITLE = "Connect the assistant to Claude", "The assistant's settings"
INTRODUCTION = (
    "The assistant uses Claude, an AI model by Anthropic. It needs an API key from your own "
    "Anthropic account, and Anthropic bills you for what you use."
)
MAKE_KEY = (
    f'1. <a href="{KEYS_URL}">Make an API key</a> in the Claude Console, with one workspace as '
    "its scope. A claude.ai plan, such as Pro or Max, isn't an API key."
)
SET_LIMIT = (
    f'2. We recommend a <a href="{LIMITS_URL}">monthly spending limit</a>, also in the Claude '
    "Console."
)
ENTER_KEY = "3. Enter the key:"
WHERE_KEPT = (
    "The key is kept in this computer's password store, never in Orange's settings or a workflow."
)


def _costs() -> str:
    """What the models cost, from the tests."""
    first = " and ".join(
        f"{model.first_cents:.0f} cents with {model.family.title()}" for model in MODELS
    )
    following = " and ".join(f"{model.next_cents:.0f}" for model in MODELS)
    return (
        f"A long description of a workflow costs about {first}. The next message within 5 "
        f"minutes costs about {following} cents. In our tests, both did equally well."
    )


class SetupPage(TextPage):
    """Shows the state of the ``account``, and changes it."""

    def __init__(self, account: ClaudeAccount, parent: QWidget | None = None):
        super().__init__(parent)
        self.account = account
        #: The last key was entered here, not in another window.
        self.has_new_key = False
        self._is_problem = False
        self.title = self.add_heading("", 1.3)
        self.introduction = self.add_text(INTRODUCTION)
        self.add_text(MAKE_KEY)
        self.add_text(SET_LIMIT)
        label = self.add_text(ENTER_KEY)
        self.field = SecretField()
        self.field.setAccessibleName("Anthropic API key")
        label.setBuddy(self.field)
        self.field.textChanged.connect(self._update_buttons)
        self.field.returnPressed.connect(self.save)
        self.rows.addWidget(self.field)
        self.save_button = QPushButton("Check and save", autoDefault=False)
        self.save_button.setProperty("look", "main")
        self.save_button.clicked.connect(self.save)
        self.remove_button = QPushButton("Remove key", autoDefault=False)
        self.remove_button.setProperty("look", "plain")
        self.remove_button.clicked.connect(self.remove)
        buttons = QHBoxLayout()
        buttons.addWidget(self.save_button)
        buttons.addWidget(self.remove_button)
        buttons.addStretch(1)
        self.rows.addLayout(buttons)
        self.message = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.rows.addWidget(self.message)
        self.where_kept = self.add_text(WHERE_KEPT)

        self.rows.addSpacing(6)
        self.add_heading("Model")
        self.models = QButtonGroup(self)
        for number, model in enumerate(MODELS):
            button = QRadioButton(model.name)
            self.models.addButton(button, number)
            self.rows.addWidget(button)
        self.models.idClicked.connect(self._choose)
        self.add_text(_costs())
        self.rows.addSpacing(6)
        self.add_heading(WHAT_IS_SENT_TITLE)
        self.add_note(WHAT_IS_SENT)
        self.rows.addStretch(1)

        account.changed.connect(self.refresh)
        account.accepted.connect(self.field.clear)
        self.refresh()

    def changeEvent(self, event: QEvent) -> None:
        """Take the colors of a new theme."""
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange and hasattr(self, "message"):
            self._show(self.message.text(), self._is_problem)

    def _show(self, message: str, is_problem: bool) -> None:
        """Show what happened, below the field."""
        self._is_problem = is_problem
        palette = self.palette()
        if is_problem:
            palette.setColor(self.message.foregroundRole(), error_color(palette))
        self.message.setPalette(palette)
        self.message.setText(message)
        self.message.setVisible(bool(message))

    def show_error(self, text: str) -> None:
        """Show an error of the page itself."""
        self._show(text, is_problem=True)

    @Slot()
    @shows_errors
    def refresh(self) -> None:
        """Show the account as it is now."""
        account = self.account
        self.title.setText(LATER_TITLE if account.has_key else FIRST_TITLE)
        self.field.setPlaceholderText("Another key" if account.has_key else "sk-ant-…")
        self._show(account.message, account.is_problem)
        for text in (self.introduction, self.where_kept):
            text.setVisible(not account.has_key)
        self.models.button(MODELS.index(account.model)).setChecked(True)
        self._update_buttons()

    @Slot()
    @shows_errors
    def _update_buttons(self) -> None:
        account = self.account
        self.field.setReadOnly(account.is_busy)  # it keeps the focus
        self.save_button.setEnabled(not account.is_busy and bool(self.field.text().strip()))
        self.remove_button.setVisible(account.has_key)
        self.remove_button.setEnabled(not account.is_busy)

    @Slot()
    @shows_errors
    def save(self) -> None:
        """Check and save the key in the field."""
        if self.save_button.isEnabled():
            self.has_new_key = True
            self.account.use_key(tidy_key(self.field.text()))

    @Slot()
    @shows_errors
    def remove(self) -> None:
        """Delete the key from this computer."""
        self.account.remove_key()

    @Slot(int)
    @shows_errors
    def _choose(self, number: int) -> None:
        self.account.choose(MODELS[number])
