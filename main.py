import os
import time
import json
import requests
from dotenv import load_dotenv

HF_API_BASE = "https://router.huggingface.co/hf-inference/models"
DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"


def load_token() -> str:
    load_dotenv()
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_API_KEY")
    if not token:
        raise ValueError("HF_TOKEN vai HUGGINGFACE_API_KEY nav atrasts .env failā!")
    return token


def query_model(model: str, prompt: str, token: str) -> str:
    url = f"{HF_API_BASE}/{model}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }
    payload = {"inputs": prompt}

    for attempt in range(3):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
        except requests.exceptions.RequestException as e:
            print(f"Kļūda savienojumā: {e}")
            time.sleep(5)
            continue

        if resp.status_code == 200:
            break
        elif resp.status_code == 503:
            print("Modelis tiek ielādēts... gaidām 5 sekundes.")
            time.sleep(5)
            continue
        elif resp.status_code == 401:
            return "Autentifikācijas kļūda — pārbaudi HF_TOKEN .env failā."
        elif resp.status_code == 404:
            return f"Modelis '{model}' nav atrasts."
        else:
            print(f"Kļūda {resp.status_code}: {resp.text}")
            return "Kļūda vaicājumā."

    try:
        data = resp.json()
    except json.JSONDecodeError:
        return resp.text

    if isinstance(data, list) and len(data) > 0:
        if "generated_text" in data[0]:
            return data[0]["generated_text"].strip()
        if "summary_text" in data[0]:
            return data[0]["summary_text"].strip()
    elif isinstance(data, dict):
        if "generated_text" in data:
            return data["generated_text"].strip()
        elif "error" in data:
            return f"API kļūda: {data['error']}"

    return str(data)


def summarize_text(text: str, token: str) -> str:
    prompt = f"Kopsavilkums par šo tekstu īsi un skaidri latviski:\n{text}"
    return query_model(DEFAULT_MODEL, prompt, token)


def generate_keywords(text: str, n: int, token: str) -> str:
    prompt = f"Izraksti {n} atslēgvārdus no šī teksta (atdalītus ar komatiem):\n{text}"
    return query_model(DEFAULT_MODEL, prompt, token)


def generate_quiz(text: str, token: str) -> str:
    prompt = (
        "Izveido 3 testa jautājumus ar 4 atbilžu variantiem (a, b, c, d), "
        "balstoties uz šo tekstu, un norādi pareizās atbildes:\n"
        f"{text}"
    )
    return query_model(DEFAULT_MODEL, prompt, token)


def main():
    try:
        token = load_token()
    except ValueError as e:
        print(e)
        return

    file = input("Ievadi .txt faila nosaukumu: ")
    if not file.endswith(".txt"):
        file += ".txt"

    if not os.path.exists(file):
        print(f"Fails '{file}' netika atrasts!")
        return

    with open(file, "r", encoding="utf-8") as f:
        text = f.read().strip()

    if not text:
        print("Fails ir tukšs!")
        return

    print("\nĢenerēju kopsavilkumu...")
    summary = summarize_text(text, token)
    print("\nKopsavilkums:\n", summary)

    try:
        num_kw = int(input("\nCik atslēgvārdus ģenerēt?: "))
    except ValueError:
        print("Lūdzu ievadi skaitli!")
        return

    print("\nĢenerēju atslēgvārdus...")
    keywords = generate_keywords(summary, num_kw, token)
    print("\nAtslēgvārdi:\n", keywords)

    print("\nĢenerēju jautājumus...")
    quiz = generate_quiz(summary, token)
    print("\nĢenerētie jautājumi:\n", quiz)

    print("\nDarbs pabeigts!")


if __name__ == "__main__":
    main()

