import os, json, sys, tempfile
import requests
import check_pdf

TOKEN = os.environ.get("SLACK_BOT_TOKEN", "")
FILE_URL = os.environ.get("FILE_URL", "")
CHANNEL = os.environ.get("CHANNEL", "")
THREAD_TS = os.environ.get("THREAD_TS", "")
PLAN = os.environ.get("PLAN", "{}")

def post(text):
    if not TOKEN:
        print("[dry run, not posting to Slack]\n" + text)
        return
    r = requests.post("https://slack.com/api/chat.postMessage",
                      headers={"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json"},
                      json={"channel": CHANNEL, "thread_ts": THREAD_TS, "text": text, "unfurl_links": False}, timeout=30)
    if not r.json().get("ok"):
        print("Slack error:", r.text)

def download(dest):
    if FILE_URL.startswith("file://"):
        data = open(FILE_URL[7:], "rb").read()
    else:
        r = requests.get(FILE_URL, headers={"Authorization": "Bearer " + TOKEN}, timeout=120, allow_redirects=True)
        r.raise_for_status()
        data = r.content
    if not data.startswith(b"%PDF"):
        raise RuntimeError("Slack did not return a PDF. Check the bot has the files:read permission and is in the channel.")
    open(dest, "wb").write(data)

def main():
    try:
        plan = json.loads(PLAN)
        with tempfile.TemporaryDirectory() as tmp:
            pdf = os.path.join(tmp, "book.pdf")
            download(pdf)
            results = check_pdf.evaluate(pdf, plan)
            post(check_pdf.format_report(results, check_pdf.page_count(pdf)))
    except Exception as e:
        post("The file check failed: %s" % e)
        sys.exit(1)

if __name__ == "__main__":
    main()
