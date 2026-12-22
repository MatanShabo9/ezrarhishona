"""CLI demo:  python app.py "איך עוצרים דימום?"   (no args = interactive)"""
import sys

from src.rag import FirstAidRAG


def main() -> None:
    rag = FirstAidRAG()
    if len(sys.argv) > 1:
        print(rag.answer(" ".join(sys.argv[1:]))["text"])
        return
    print("כל אחד מע״ר — מדריך למע״ר המתחיל (מידע כללי בלבד; בחירום 101). 'יציאה' לסיום.")
    while True:
        q = input("\nשאלה: ").strip()
        if q in {"יציאה", "exit", "quit", ""}:
            break
        print(rag.answer(q)["text"])


if __name__ == "__main__":
    main()
