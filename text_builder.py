def apply_sign_to_text(text: str, sign: str) -> str:
    if sign == "space":
        return text + " "
    if sign == "del":
        return text[:-1]
    if sign == "nothing":
        return text
    return text + sign


class SpellingBuffer:
    def __init__(self) -> None:
        self.text = ""
        self._last_sign: str | None = None
        self.pending_sign: str | None = None

    def propose(self, sign: str) -> None:
        if sign == "nothing":
            if self.pending_sign is None:
                self.rearm()
            return
        if sign == self._last_sign:
            self.pending_sign = None
            return
        self.pending_sign = sign

    def confirm_pending(self) -> bool:
        if self.pending_sign is None:
            return False

        self.text = apply_sign_to_text(self.text, self.pending_sign)
        self._last_sign = self.pending_sign
        self.pending_sign = None
        return True

    def reject_pending(self) -> bool:
        if self.pending_sign is None:
            return False

        self._last_sign = self.pending_sign
        self.pending_sign = None
        return True

    def accept(self, sign: str) -> None:
        if sign == "nothing":
            self._last_sign = None
            return
        if sign == self._last_sign:
            return

        self.text = apply_sign_to_text(self.text, sign)
        self._last_sign = sign

    def rearm(self) -> None:
        self._last_sign = None

    def clear(self) -> None:
        self.text = ""
        self.pending_sign = None
        self._last_sign = None
