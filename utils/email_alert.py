import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import os
from datetime import datetime

def send_alert(transaction_details, smtp_server="smtp.gmail.com", port=587):
    """
    Sends a fraud alert email. If credentials are not set in the environment,
    it falls back to a simulated log-based alerting system.
    """
    sender_email = os.environ.get("ALERT_SENDER_EMAIL")
    recipient_email = os.environ.get("ALERT_RECIPIENT_EMAIL")
    email_password = os.environ.get("ALERT_EMAIL_PASSWORD")
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    alert_subject = f"⚠️ CRITICAL ALERT: Fraudulent Transaction Detected - Org Account: {transaction_details.get('nameOrig', 'Unknown')}"
    
    alert_body = f"""
    =========================================
    🚨 FINANCIAL FRAUD SYSTEM ALARM 🚨
    =========================================
    Timestamp: {timestamp}
    
    A transaction has triggered critical fraud risk parameters and has been flagged.
    
    Transaction Details:
    --------------------
    - Origin Account     : {transaction_details.get('nameOrig')}
    - Destination Account: {transaction_details.get('nameDest')}
    - Transaction Type   : {transaction_details.get('type')}
    - Amount             : ${transaction_details.get('amount'):,.2f}
    - Account Type       : {transaction_details.get('acct_type')}
    - Branch Country     : {transaction_details.get('branch')}
    - Unusual Logins     : {transaction_details.get('unusuallogin')}
    - Balances (Orig)    : Old: ${transaction_details.get('oldbalanceOrg'):,.2f} | New: ${transaction_details.get('newbalanceOrig'):,.2f}
    - Balances (Dest)    : Old: ${transaction_details.get('oldbalanceDest'):,.2f} | New: ${transaction_details.get('newbalanceDest'):,.2f}
    
    Risk Metrics:
    -------------
    - XGBoost Probability   : {transaction_details.get('risk_scores', {}).get('xgboost', 0.0)*100:.2f}%
    - Random Forest Score   : {transaction_details.get('risk_scores', {}).get('random_forest', 0.0)*100:.2f}%
    - Autoencoder Error     : {transaction_details.get('risk_scores', {}).get('autoencoder', 0.0):.4f}
    - Isolation Forest Score: {transaction_details.get('risk_scores', {}).get('isolation_forest', 0.0):.4f}
    
    Recommended Action:
    -------------------
    The transaction has been temporarily held. Please verify with the customer immediately or lock the card.
    
    Financial Fraud Detection Platform
    """
    
    if sender_email and recipient_email and email_password:
        try:
            msg = MIMEMultipart()
            msg['From'] = sender_email
            msg['To'] = recipient_email
            msg['Subject'] = alert_subject
            msg.attach(MIMEText(alert_body, 'plain'))
            
            server = smtplib.SMTP(smtp_server, port)
            server.starttls()
            server.login(sender_email, email_password)
            server.sendmail(sender_email, recipient_email, msg.as_string())
            server.quit()
            print(f"[SMTP Alert] Real email alert sent successfully to {recipient_email}.")
            return True, "Email Sent Successfully"
        except Exception as e:
            err_msg = f"[SMTP Alert Error] Failed to send email alert: {str(e)}"
            print(err_msg)
            write_to_alert_log(alert_subject, alert_body, status=f"SMTP Error: {str(e)}")
            return False, err_msg
    else:
        write_to_alert_log(alert_subject, alert_body, status="Simulated Log Triggered")
        return True, "Simulation logged successfully"

def write_to_alert_log(subject, body, status="OK"):
    os.makedirs("logs", exist_ok=True)
    log_file = "logs/alerts_log.txt"
    
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"\n--- ALERT LOGGED ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')}) ---\n")
        f.write(f"Status: {status}\n")
        f.write(f"Subject: {subject}\n")
        f.write(body)
        f.write("\n" + "="*50 + "\n")
        
    print(f"[Alert System] Simulated log alert written to '{log_file}'.")
