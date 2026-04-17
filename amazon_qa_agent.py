import json
import os
import re
import textwrap
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from google.adk.agents.llm_agent import Agent
from google import genai
from google.genai import errors as genai_errors
from selenium import webdriver
from selenium.common.exceptions import TimeoutException
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait
from webdriver_manager.chrome import ChromeDriverManager


DOWNLOADS_DIR = Path.home() / "Downloads"
RUNS_DIR = DOWNLOADS_DIR / "amazon_qa_runs"
TARGET_URL = "https://www.amazon.in"
GENERATION_MODELS = ["gemini-2.5-flash", "gemini-2.0-flash"]


root_agent = Agent(
    model="gemini-2.5-flash",
    name="root_agent",
    description="A helpful assistant for QA automation generation.",
    instruction=(
        "Help convert a user story into test cases, Selenium code, and a "
        "live browser execution summary."
    ),
)


def get_client() -> genai.Client:
    google_api_key = os.getenv("GOOGLE_API_KEY")
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    api_key = google_api_key or gemini_api_key
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY or GEMINI_API_KEY is not set. Please set one before running this script."
        )
    if google_api_key and gemini_api_key:
        print("Both GOOGLE_API_KEY and GEMINI_API_KEY are set. Using GOOGLE_API_KEY.")
    return genai.Client(api_key=api_key)


def create_run_paths() -> dict:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / timestamp
    screenshots_dir = run_dir / "screenshots"
    run_dir.mkdir(parents=True, exist_ok=True)
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    return {
        "run_dir": run_dir,
        "screenshots_dir": screenshots_dir,
        "excel_path": DOWNLOADS_DIR / f"test_cases_{timestamp}.xlsx",
        "code_path": DOWNLOADS_DIR / f"generated_selenium_{timestamp}.py",
        "summary_path": run_dir / "execution_summary.json",
    }


def generate_from_ai(user_story: str) -> dict:
    prompt = textwrap.dedent(
        f"""
        You are a senior QA automation engineer.

        User story:
        {user_story}

        Target website: {TARGET_URL}

        Return valid JSON only with this shape:
        {{
          "scenario_name": "short title",
          "search_term": "best keyword to search on Amazon based on the user story",
          "test_cases": [
            {{
              "id": "TC_001",
              "title": "name",
              "precondition": "text",
              "steps": ["step 1", "step 2"],
              "expected_result": "text"
            }}
          ],
          "selenium_code": "full runnable Python Selenium script as a string"
        }}

        Rules:
        - The JSON must be parseable with json.loads.
        - Include 3 to 5 practical test cases.
        - The selenium_code must automate Amazon search for the search_term.
        - Do not wrap the JSON in markdown fences.
        """
    ).strip()

    client = get_client()
    last_error = None

    for model_name in GENERATION_MODELS:
        for attempt in range(1, 4):
            try:
                print(f"Trying Gemini model '{model_name}' (attempt {attempt}/3)...")
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                content = extract_json_text(response.text)
                return json.loads(content)
            except (genai_errors.ServerError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < 3:
                    wait_seconds = attempt * 3
                    print(f"Retrying after {wait_seconds} seconds because Gemini response was unavailable or invalid...")
                    time.sleep(wait_seconds)
            except genai_errors.ClientError as exc:
                raise RuntimeError(
                    "Gemini rejected the request. Please verify the API key, project access, and model availability."
                ) from exc

        print(f"Model '{model_name}' did not respond cleanly. Falling back to the next model...")

    raise RuntimeError(
        "Gemini is temporarily unavailable for all configured models. Please wait a minute and run the script again."
    ) from last_error


def extract_json_text(response_text: str) -> str:
    cleaned = response_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned


def clean_name(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip())
    return value[:80].strip("_") or "step"


def save_generated_code(code: str, code_path: Path) -> None:
    code_path.write_text(code, encoding="utf-8")


def start_browser() -> webdriver.Chrome:
    options = webdriver.ChromeOptions()
    options.add_argument("--start-maximized")
    options.add_argument("--disable-notifications")
    driver = webdriver.Chrome(
        service=Service(ChromeDriverManager().install()),
        options=options,
    )
    driver.get(TARGET_URL)
    return driver


def capture_screenshot(driver: webdriver.Chrome, path: Path) -> str:
    driver.save_screenshot(str(path))
    return str(path)


def record_step(results: list, driver: webdriver.Chrome, screenshots_dir: Path, step_name: str, status: str, details: str) -> None:
    screenshot_name = f"{len(results)+1:02d}_{clean_name(step_name)}_{status.lower()}.png"
    screenshot_path = screenshots_dir / screenshot_name
    capture_screenshot(driver, screenshot_path)
    results.append(
        {
            "step": step_name,
            "status": status,
            "details": details,
            "screenshot": str(screenshot_path),
        }
    )


def live_execute_search(search_term: str, screenshots_dir: Path) -> list:
    results = []
    driver = start_browser()
    wait = WebDriverWait(driver, 20)

    try:
        wait.until(EC.presence_of_element_located((By.ID, "twotabsearchtextbox")))
        record_step(
            results,
            driver,
            screenshots_dir,
            "Open Amazon home page",
            "PASS",
            "Amazon home page loaded successfully.",
        )

        search_box = driver.find_element(By.ID, "twotabsearchtextbox")
        search_box.clear()
        search_box.send_keys(search_term)
        record_step(
            results,
            driver,
            screenshots_dir,
            "Enter search keyword",
            "PASS",
            f"Entered search term: {search_term}",
        )

        search_box.send_keys(Keys.ENTER)
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "div.s-main-slot")))
        record_step(
            results,
            driver,
            screenshots_dir,
            "Submit search",
            "PASS",
            "Search results page loaded.",
        )

        results_text = driver.find_element(By.CSS_SELECTOR, "span.a-color-state").text
        record_step(
            results,
            driver,
            screenshots_dir,
            "Validate result keyword",
            "PASS",
            f"Amazon displayed result context: {results_text}",
        )

    except TimeoutException as exc:
        record_step(
            results,
            driver,
            screenshots_dir,
            "Execution timeout",
            "FAIL",
            f"Timed out while waiting for page elements: {exc}",
        )
    except Exception as exc:  # noqa: BLE001
        record_step(
            results,
            driver,
            screenshots_dir,
            "Execution error",
            "FAIL",
            f"Unexpected error: {exc}",
        )
    finally:
        driver.quit()

    return results


def save_test_cases(ai_data: dict, execution_results: list, excel_path: Path) -> None:
    test_cases_df = pd.DataFrame(ai_data["test_cases"])
    execution_df = pd.DataFrame(execution_results)

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        test_cases_df.to_excel(writer, sheet_name="TestCases", index=False)
        execution_df.to_excel(writer, sheet_name="ExecutionResults", index=False)


def save_summary(ai_data: dict, execution_results: list, paths: dict) -> None:
    summary = {
        "scenario_name": ai_data["scenario_name"],
        "search_term": ai_data["search_term"],
        "excel_path": str(paths["excel_path"]),
        "code_path": str(paths["code_path"]),
        "screenshots_dir": str(paths["screenshots_dir"]),
        "results": execution_results,
    }
    paths["summary_path"].write_text(json.dumps(summary, indent=2), encoding="utf-8")


def run_workflow(user_story: str) -> None:
    paths = create_run_paths()

    print("Generating test cases and Selenium code from AI...")
    ai_data = generate_from_ai(user_story)

    print("Saving generated Selenium code...")
    save_generated_code(ai_data["selenium_code"], paths["code_path"])

    print("Running live browser execution...")
    execution_results = live_execute_search(ai_data["search_term"], paths["screenshots_dir"])

    print("Saving Excel report to Downloads...")
    save_test_cases(ai_data, execution_results, paths["excel_path"])

    print("Saving execution summary...")
    save_summary(ai_data, execution_results, paths)

    print("\nWorkflow completed.")
    print(f"Scenario      : {ai_data['scenario_name']}")
    print(f"Search term   : {ai_data['search_term']}")
    print(f"Excel report  : {paths['excel_path']}")
    print(f"Code file     : {paths['code_path']}")
    print(f"Screenshots   : {paths['screenshots_dir']}")
    print(f"Summary JSON  : {paths['summary_path']}")


if __name__ == "__main__":
    user_story = input("Enter the user story: ").strip()
    if not user_story:
        user_story = "User should be able to search for laptop"
    run_workflow(user_story)
