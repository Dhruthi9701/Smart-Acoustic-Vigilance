"""Encoded secret question and preset answer manager for false-alarm verification."""

from dataclasses import dataclass
import hashlib
import hmac


@dataclass
class SecretQuestionManager:
    """Stores an encoded question and SHA-256 hashed preset answer."""

    question: str = "What is your preset safety code?"
    answer_hash: str = ""
    salt: str = "sav_verification_salt"

    def __post_init__(self) -> None:
        if not self.answer_hash:
            self.set_answer("safe123")

    @staticmethod
    def _hash_answer(answer: str, salt: str) -> str:
        normalized = answer.strip().lower().encode("utf-8")
        return hashlib.sha256(salt.encode("utf-8") + b":" + normalized).hexdigest()

    def set_question_and_answer(self, question: str, answer: str) -> None:
        """Update both the verification question and its hashed answer."""
        self.question = question
        self.set_answer(answer)

    def set_answer(self, answer: str) -> None:
        """Hash and store a new preset answer."""
        self.answer_hash = self._hash_answer(answer, self.salt)

    def verify(self, candidate_answer: str) -> bool:
        """Return True if candidate_answer matches the preset answer."""
        if not candidate_answer:
            return False
        candidate_hash = self._hash_answer(candidate_answer, self.salt)
        return hmac.compare_digest(candidate_hash, self.answer_hash)
