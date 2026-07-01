"""
Email Drafting Agent using CrewAI.

A two-agent crew that drafts professional emails:
- Analyst agent: understands context and tone requirements
- Writer agent: drafts the final email

Usage:
    python agent.py
    python agent.py --context "Follow up on the Q3 proposal sent last week" --tone "professional"
    python agent.py --to someone@example.com --create-draft
"""

import argparse
import base64
import os
import re
from email.mime.text import MIMEText

from crewai import LLM, Agent, Crew, Process, Task
from dotenv import load_dotenv

load_dotenv()

GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]
CREDENTIALS_PATH = os.path.join(os.path.dirname(__file__), "credentials.json")
TOKEN_PATH = os.path.join(os.path.dirname(__file__), "token.json")


def get_gmail_service():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    creds = None
    if os.path.exists(TOKEN_PATH):
        creds = Credentials.from_authorized_user_file(TOKEN_PATH, GMAIL_SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not os.path.exists(CREDENTIALS_PATH):
                raise FileNotFoundError(
                    f"Missing {CREDENTIALS_PATH}. Download OAuth client credentials "
                    "(Desktop app) from Google Cloud Console and save them there."
                )
            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_PATH, GMAIL_SCOPES)
            creds = flow.run_local_server(port=0)
        with open(TOKEN_PATH, "w") as token_file:
            token_file.write(creds.to_json())

    return build("gmail", "v1", credentials=creds)


def parse_subject_and_body(email_text: str) -> tuple[str, str]:
    match = re.search(r"^Subject:\s*(.+)$", email_text, re.MULTILINE)
    subject = match.group(1).strip() if match else "Follow up"
    body = email_text[match.end():].strip() if match else email_text.strip()
    return subject, body


def create_gmail_draft(to_email: str, email_text: str) -> str:
    subject, body = parse_subject_and_body(email_text)
    service = get_gmail_service()

    message = MIMEText(body)
    message["to"] = to_email
    message["subject"] = subject
    raw = base64.urlsafe_b64encode(message.as_bytes()).decode()

    draft = service.users().drafts().create(userId="me", body={"message": {"raw": raw}}).execute()
    return draft["id"]


def list_unread_inbox_messages(service, max_results: int = 10) -> list[dict]:
    response = (
        service.users()
        .messages()
        .list(userId="me", labelIds=["INBOX", "UNREAD"], maxResults=max_results, q="-category:promotions -category:social")
        .execute()
    )
    return response.get("messages", [])


def get_message_detail(service, message_id: str) -> dict:
    message = service.users().messages().get(userId="me", id=message_id, format="full").execute()
    headers = {h["name"].lower(): h["value"] for h in message["payload"].get("headers", [])}

    def extract_text(payload) -> str:
        if payload.get("mimeType") == "text/plain" and payload.get("body", {}).get("data"):
            return base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8", errors="ignore")
        for part in payload.get("parts", []):
            text = extract_text(part)
            if text:
                return text
        return ""

    return {
        "id": message["id"],
        "thread_id": message["threadId"],
        "from": headers.get("from", ""),
        "subject": headers.get("subject", "(no subject)"),
        "message_id_header": headers.get("message-id", ""),
        "body": extract_text(message["payload"])[:2000],
    }


def send_reply(service, original: dict, reply_body: str) -> str:
    subject = original["subject"]
    if not subject.lower().startswith("re:"):
        subject = f"Re: {subject}"

    message = MIMEText(reply_body)
    message["to"] = original["from"]
    message["subject"] = subject
    message["In-Reply-To"] = original["message_id_header"]
    message["References"] = original["message_id_header"]
    raw = base64.urlsafe_b64encode(message.as_bytes()).decode()

    body = {"raw": raw, "threadId": original["thread_id"]}
    result = service.users().messages().send(userId="me", body=body).execute()
    service.users().messages().modify(userId="me", id=original["id"], body={"removeLabelIds": ["UNREAD"]}).execute()
    return result["id"]


def draft_reply(service, original: dict, reply_body: str) -> str:
    subject = original["subject"]
    if not subject.lower().startswith("re:"):
        subject = f"Re: {subject}"

    message = MIMEText(reply_body)
    message["to"] = original["from"]
    message["subject"] = subject
    message["In-Reply-To"] = original["message_id_header"]
    message["References"] = original["message_id_header"]
    raw = base64.urlsafe_b64encode(message.as_bytes()).decode()

    body = {"message": {"raw": raw, "threadId": original["thread_id"]}}
    result = service.users().drafts().create(userId="me", body=body).execute()
    return result["id"]


def build_email_crew(context: str, tone: str, recipient: str) -> str:
    llm = LLM(
        model=f"ollama/{os.getenv('OLLAMA_MODEL', 'llama3.1')}",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3,
    )

    analyst = Agent(
        role="Email Context Analyst",
        goal="Understand the email context, extract key points, and define the structure",
        backstory="You are an expert business communication analyst who distills complex situations into clear email requirements.",
        llm=llm,
        verbose=False,
    )

    writer = Agent(
        role="Professional Email Writer",
        goal="Draft clear, concise, and effective professional emails",
        backstory="You are a professional copywriter specializing in business emails that get responses.",
        llm=llm,
        verbose=False,
    )

    analyze_task = Task(
        description=f"""Analyze this email requirement:
Context: {context}
Recipient: {recipient}
Desired tone: {tone}

Extract: purpose, key points to cover, call to action, subject line suggestion.""",
        agent=analyst,
        expected_output="Structured email brief: purpose, key points, CTA, and suggested subject line",
    )

    write_task = Task(
        description=f"""Using the analysis, draft a complete professional email.
Tone: {tone}. Recipient: {recipient}.
Include: Subject line, greeting, body paragraphs, closing, signature placeholder.
Keep it concise — under 200 words for the body.""",
        agent=writer,
        expected_output="Complete formatted email ready to send",
        context=[analyze_task],
    )

    crew = Crew(
        agents=[analyst, writer],
        tasks=[analyze_task, write_task],
        process=Process.sequential,
        verbose=False,
    )

    result = crew.kickoff()
    return str(result)


def main():
    parser = argparse.ArgumentParser(description="Email Drafting Agent")
    parser.add_argument("--context", default="Follow up on our product demo from last Tuesday. They seemed interested but haven't responded.", help="Email context/purpose")
    parser.add_argument("--tone", default="professional and friendly", help="Email tone")
    parser.add_argument("--recipient", default="a potential client", help="Who the email is for (descriptive, used to guide the writing)")
    parser.add_argument("--to", dest="to_email", help="Recipient's email address, required with --create-draft")
    parser.add_argument("--create-draft", action="store_true", help="Create the drafted email as a real Gmail draft")
    parser.add_argument("--scan-inbox", action="store_true", help="Scan unread inbox emails and reply to each")
    parser.add_argument("--auto-send", action="store_true", help="With --scan-inbox, send replies immediately instead of creating drafts")
    parser.add_argument("--max-emails", type=int, default=5, help="Max unread emails to process with --scan-inbox")
    args = parser.parse_args()

    if args.create_draft and not args.to_email:
        parser.error("--create-draft requires --to <email address>")

    if args.scan_inbox:
        scan_and_reply(args.tone, args.max_emails, args.auto_send)
        return

    print(f"\n✉️  Drafting email...\n")
    email = build_email_crew(args.context, args.tone, args.recipient)

    print("=" * 60)
    print("📧 DRAFTED EMAIL")
    print("=" * 60)
    print(email)

    if args.create_draft:
        draft_id = create_gmail_draft(args.to_email, email)
        print("\n" + "=" * 60)
        print(f"✅ Gmail draft created (id: {draft_id})")
        print("=" * 60)


def scan_and_reply(tone: str, max_emails: int, auto_send: bool) -> None:
    service = get_gmail_service()
    messages = list_unread_inbox_messages(service, max_results=max_emails)

    if not messages:
        print("No unread emails found in inbox.")
        return

    print(f"\n📥 Found {len(messages)} unread email(s). Drafting replies...\n")

    for msg_ref in messages:
        original = get_message_detail(service, msg_ref["id"])
        print("=" * 60)
        print(f"From: {original['from']}")
        print(f"Subject: {original['subject']}")
        print("=" * 60)

        context = f"Reply to this email:\n\nSubject: {original['subject']}\n\n{original['body']}"
        reply_text = build_email_crew(context, tone, original["from"])
        _, reply_body = parse_subject_and_body(reply_text)

        print(reply_body)

        if auto_send:
            result_id = send_reply(service, original, reply_body)
            print(f"\n✅ Reply sent (id: {result_id})\n")
        else:
            result_id = draft_reply(service, original, reply_body)
            print(f"\n✅ Reply drafted (id: {result_id})\n")


if __name__ == "__main__":
    main()