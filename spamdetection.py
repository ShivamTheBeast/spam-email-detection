import os
import base64
import pickle
import pandas as pd
import streamlit as st
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import Flow
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
import json


# Gmail read-only access scope
GMAIL_ACCESS = ['https://www.googleapis.com/auth/gmail.readonly']


# Train the model
@st.cache_resource
def load_classifier():
    df = pd.read_csv("spam.csv")
    df.drop_duplicates(inplace=True)

    # Rename labels
    df['Category'] = df['Category'].replace(['ham', 'spam'], ['Not Spam', 'Spam'])

    emails = df['Message']
    labels = df['Category']

    # Split data
    X_train, X_eval, y_train, y_eval = train_test_split(
        emails, labels, test_size=0.25, random_state=7
    )

    # Vectorize text
    vectorizer = CountVectorizer(stop_words='english', max_features=3000)
    X_train_vec = vectorizer.fit_transform(X_train)

    # Fit model
    classifier = MultinomialNB(alpha=0.1)
    classifier.fit(X_train_vec, y_train)

    # Check accuracy
    X_eval_vec = vectorizer.transform(X_eval)
    score = classifier.score(X_eval_vec, y_eval)

    return vectorizer, classifier, round(score * 100, 2)


vectorizer, classifier, model_score = load_classifier()


# Predict spam or not
def analyse_message(text):
    transformed = vectorizer.transform([text]).toarray()
    prediction  = classifier.predict(transformed)
    return prediction[0]


# Gmail login (Web Flow)
def connect_to_gmail():
    # Load Google config from Streamlit Secrets
    try:
        client_config = json.loads(st.secrets["google_oauth"])
        redirect_uri = st.secrets["redirect_uri"]
    except KeyError:
        st.error("Missing Streamlit Secrets! Please set 'google_oauth' and 'redirect_uri' in your app settings.")
        st.stop()

    flow = Flow.from_client_config(
        client_config,
        scopes=GMAIL_ACCESS,
        redirect_uri=redirect_uri
    )

    # 1. Check if we already logged in and saved credentials in session_state
    if "gmail_creds" in st.session_state:
        creds_data = st.session_state["gmail_creds"]
        creds = Credentials.from_authorized_user_info(creds_data)
        
        if creds.valid:
            return build('gmail', 'v1', credentials=creds)
        elif creds.expired and creds.refresh_token:
            creds.refresh(Request())
            st.session_state["gmail_creds"] = json.loads(creds.to_json())
            return build('gmail', 'v1', credentials=creds)

    # 2. Check if Google just redirected us back with a special 'code' in the URL
    if "code" in st.query_params:
        code = st.query_params["code"]
        try:
            flow.fetch_token(code=code)
            creds = flow.credentials
            st.session_state["gmail_creds"] = json.loads(creds.to_json())
            
            # Clean up the URL and reload
            st.query_params.clear()
            st.rerun()
        except Exception as e:
            st.error(f"Authentication failed: {e}")
            st.stop()

    # 3. If we are not logged in, generate a login link and stop the app
    auth_url, _ = flow.authorization_url(prompt='consent', access_type='offline')
    
    st.warning("🔒 You need to authorize this app to scan your Gmail inbox.")
    st.markdown(f'<a href="{auth_url}" target="_self" style="display: inline-block; padding: 10px 20px; background-color: #4285F4; color: white; text-align: center; text-decoration: none; border-radius: 5px; font-weight: bold;">Sign in with Google</a>', unsafe_allow_html=True)
    st.stop()


# Fetch emails from inbox
def pull_inbox(gmail_client, total=10):
    response = gmail_client.users().messages().list(
        userId='me',
        labelIds=['INBOX'],
        maxResults=total
    ).execute()

    raw_list = response.get('messages', [])
    inbox    = []

    for item in raw_list:
        full_mail = gmail_client.users().messages().get(
            userId='me',
            id=item['id'],
            format='full'
        ).execute()

        meta    = full_mail['payload']['headers']
        subject = next((h['value'] for h in meta if h['name'] == 'Subject'), 'No Subject')
        sender  = next((h['value'] for h in meta if h['name'] == 'From'), 'Unknown')
        content = extract_text(full_mail['payload'])

        inbox.append({
            'from'   : sender,
            'subject': subject,
            'content': content
        })

    return inbox


# Decode email body
def extract_text(payload):
    text = ""

    if 'parts' in payload:
        for chunk in payload['parts']:
            if chunk['mimeType'] == 'text/plain':
                raw  = chunk['body'].get('data', '')
                text = base64.urlsafe_b64decode(raw).decode('utf-8', errors='ignore')
                break
            elif 'parts' in chunk:
                for nested in chunk['parts']:
                    if nested['mimeType'] == 'text/plain':
                        raw  = nested['body'].get('data', '')
                        text = base64.urlsafe_b64decode(raw).decode('utf-8', errors='ignore')
                        break
    else:
        raw = payload['body'].get('data', '')
        if raw:
            text = base64.urlsafe_b64decode(raw).decode('utf-8', errors='ignore')

    return text if text else "No content available"


# UI setup
st.set_page_config(page_title="Spam Email Detection", layout="wide")

st.title("Spam Email Detection")
st.caption(f"Model Accuracy: {model_score}%")
st.markdown("---")

manual_tab, gmail_tab = st.tabs(["Check a Message", "Scan My Gmail"])


#  manual check
with manual_tab:
    st.subheader("Enter a message to check")
    user_input = st.text_area("Your message here...", height=160)

    if st.button("Validate", key="check_msg"):
        if not user_input.strip():
            st.warning("Please enter some text first.")
        else:
            verdict = analyse_message(user_input)
            if verdict == "Spam":
                st.error("Result: SPAM")
            else:
                st.success("Result: Not Spam")


# Gmail scanner
with gmail_tab:
    st.subheader("Scan your Gmail inbox")
    st.info("This app only reads your emails. Nothing is modified or deleted.")

    scan_count = st.slider("Number of emails to scan:", 5, 30, 10)

    if st.button("Connect and Scan Gmail", key="scan_gmail"):
        try:
            with st.spinner("Connecting to Gmail..."):
                gmail = connect_to_gmail()

            with st.spinner(f"Fetching {scan_count} emails..."):
                inbox = pull_inbox(gmail, total=scan_count)

            st.success(f"{len(inbox)} emails loaded. Running analysis...")
            st.markdown("---")

            spam_total = 0
            safe_total = 0

            for mail in inbox:
                combined = mail['subject'] + " " + mail['content']
                verdict  = analyse_message(combined)

                if verdict == "Spam":
                    spam_total += 1
                    with st.expander(f"SPAM - {mail['subject'][:55]}"):
                        st.write(f"Sender  : {mail['from']}")
                        st.write(f"Subject : {mail['subject']}")
                        st.write(f"Preview : {mail['content'][:250]}...")
                else:
                    safe_total += 1
                    with st.expander(f"Not Spam - {mail['subject'][:55]}"):
                        st.write(f"Sender  : {mail['from']}")
                        st.write(f"Subject : {mail['subject']}")
                        st.write(f"Preview : {mail['content'][:250]}...")

            # Summary
            st.markdown("---")
            st.subheader("Scan Summary")
            c1, c2, c3 = st.columns(3)
            c1.metric("Emails Scanned", len(inbox))
            c2.metric("Spam Detected",  spam_total)
            c3.metric("Not Spam",       safe_total)

        except Exception as err:
            st.error(f"Something went wrong: {err}")