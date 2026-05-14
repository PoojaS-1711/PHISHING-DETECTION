"""
Phishing Email Detection Model
================================
Uses Scikit-learn with TF-IDF + hand-crafted URL/structural features
to classify emails as Phishing or Safe.
"""
 
import numpy as np
import pandas as pd
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix
import warnings
warnings.filterwarnings('ignore')
 
# ─────────────────────────────────────────────
# 1. SYNTHETIC DATASET
# ─────────────────────────────────────────────
 
PHISHING_EMAILS = [
    ("URGENT: Your account has been compromised! Click http://secure-login-verify.xyz/account to reset your password immediately or your account will be suspended.", 1),
    ("Congratulations! You've won $5,000,000. Claim your prize at http://prize-winner-claim.tk/verify now!", 1),
    ("Your PayPal account is limited. Verify at http://paypal-secure-update.info/login to avoid suspension.", 1),
    ("Dear customer, your bank account needs immediate verification. Visit http://bankofamerica-alert.xyz/secure", 1),
    ("Action Required: Your Apple ID has been locked. Click http://apple-id-verify.net/unlock to restore access.", 1),
    ("You have a pending package! Confirm delivery address: http://fedex-tracking-update.xyz/confirm?id=8823", 1),
    ("Your Netflix subscription is expiring! Update payment at http://netflix-billing-update.tk/payment", 1),
    ("ALERT: Suspicious activity detected on your account. Login at http://secure-account-alert.xyz immediately!", 1),
    ("IRS Tax Refund Notice: You are eligible for $3,200 refund. Submit info at http://irs-refund-claim.info/apply", 1),
    ("Your password will expire in 24 hours! Update now at http://corporate-password-reset.xyz/update", 1),
    ("Win a free iPhone 15! You've been selected. Click http://iphone-giveaway-winner.tk/claim?user=winner", 1),
    ("Dear user, verify your email address or your account will be deleted. http://account-verify-urgent.xyz/confirm", 1),
    ("Security Alert: Someone tried to access your account. Click http://google-security-verify.net/secure", 1),
    ("Your credit card has been charged $499. If not authorized, click http://dispute-charge-now.xyz/cancel", 1),
    ("FINAL WARNING: Your domain will expire! Renew at http://domain-renewal-alert.xyz/renew?id=2938472", 1),
    ("Dear Winner, Your email won £1,000,000 in our lottery. Send details to claim@lottery-winner.tk", 1),
    ("Verify your identity to continue using your Microsoft account at http://microsoft-verify-id.xyz/login", 1),
    ("Your Amazon order has been cancelled. Review at http://amazon-order-issue.xyz/dispute?order=928374", 1),
    ("Urgent: Your social security number has been suspended. Call 1-800-000-0000 or visit http://ssa-verify.xyz", 1),
    ("You have been selected for a $1,000 Walmart gift card! Claim at http://walmart-gift-offer.tk/claim", 1),
    ("Account suspension notice: Log in at http://instagram-account-verify.xyz/confirm to keep your account.", 1),
    ("Your PayPal transaction of $250 is on hold. Verify at http://paypal-hold-verify.xyz/confirm", 1),
    ("Confirm your identity for your Wells Fargo account: http://wellsfargo-secure-login.xyz/verify", 1),
    ("HSBC Bank Alert: Unusual sign-in detected. Secure your account at http://hsbc-alert-secure.info/login", 1),
    ("Your Dropbox storage is full! Upgrade or lose files: http://dropbox-upgrade-offer.xyz/storage", 1),
    ("Get your free Covid-19 relief payment of $1,400 at http://covid-relief-payment.xyz/apply?id=us", 1),
    ("Your LinkedIn account access is restricted. Verify at http://linkedin-verify-account.xyz/confirm", 1),
    ("Attention: Unusual activity on your Chase account. Login at http://chase-secure-alert.xyz now!", 1),
    ("You have 1 unread message from HR. View it at http://hr-portal-corporate.xyz/inbox?msg=9283", 1),
    ("Your subscription to Adobe CC has been cancelled. Reactivate at http://adobe-billing-renew.xyz/pay", 1),
]
 
SAFE_EMAILS = [
    ("Hi John, just wanted to follow up on the project meeting we had last Tuesday. Please let me know if you have any questions about the deliverables.", 0),
    ("Your order #ORD-2847 has been shipped! Expected delivery is Friday, November 15. Track at amazon.com/track", 0),
    ("Team, please find attached the Q3 financial report for your review. The board meeting is scheduled for next Monday at 10 AM.", 0),
    ("Hi Sarah, I hope you're doing well! Wanted to check if we're still on for lunch on Thursday at 1 PM.", 0),
    ("Newsletter: This month's top articles on Python programming, machine learning trends, and cloud architecture.", 0),
    ("Your appointment with Dr. Smith is confirmed for November 20th at 2:30 PM at City Medical Center.", 0),
    ("Dear Team, please complete the annual performance review by end of this week. The HR portal is accessible via the intranet.", 0),
    ("Hi, thanks for your purchase! Your receipt for Order #78234 totaling $45.99 is attached to this email.", 0),
    ("Reminder: Your car insurance policy renews on December 1st. No action needed — automatic renewal is enabled.", 0),
    ("Good morning everyone, the weekly standup is at 9 AM today. Agenda: sprint review, blockers, and deployment timeline.", 0),
    ("Your GitHub pull request #342 has been reviewed and merged into main by Alice. Thanks for the contribution!", 0),
    ("Hi Mark, I've reviewed the proposal you sent and it looks great. Just a few minor comments inline — please check.", 0),
    ("Your flight AA1234 from New York to London on Nov 25 is confirmed. Check in opens 24 hours before departure.", 0),
    ("Monthly bank statement for October is now available. Log in to your account on Chase.com to view it.", 0),
    ("We've released version 3.2.1 of our software. This update includes bug fixes and performance improvements.", 0),
    ("Hi, this is a reminder that your library books are due in 3 days. You can renew them online at library.gov.", 0),
    ("The team lunch is scheduled for Friday at noon. We're going to the Italian place on 5th Avenue.", 0),
    ("Your Spotify Premium subscription has been renewed for $9.99. Thank you for being a subscriber!", 0),
    ("New comment on your blog post: 'Great article! I especially liked your breakdown of neural networks.'", 0),
    ("Please review and sign the attached NDA before our meeting next week. Let me know if you have any questions.", 0),
    ("Hi, just confirming receipt of your application. We'll review it and get back to you within 5 business days.", 0),
    ("Dear Customer, your support ticket #45892 has been resolved. Please rate your experience at our support portal.", 0),
    ("Your weekly summary from Google Analytics: 1,240 visits, 340 new users, 3.2 minute average session duration.", 0),
    ("Hi Team, the new office Wi-Fi password is: Corp2024Secure. This replaces the old one effective immediately.", 0),
    ("Congratulations on completing the Python for Data Science course! Your certificate is available for download.", 0),
    ("Good news — your loan application has been pre-approved. Please schedule a call with your loan officer.", 0),
    ("This is your monthly water bill summary. Total due: $42.00. Due date: December 10. Pay at citywater.gov.", 0),
    ("Hi Lisa, attached are the slides from yesterday's training session. Feel free to share with your team.", 0),
    ("Your child's school newsletter for November is now available. Key events: Thanksgiving play on the 22nd.", 0),
    ("Thanks for attending our webinar on cloud security. Recording and slides have been emailed to you.", 0),
]
 
all_emails = PHISHING_EMAILS + SAFE_EMAILS
df = pd.DataFrame(all_emails, columns=['text', 'label'])
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
 
# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────
 
def extract_features(text):
    """Extract hand-crafted structural and URL features."""
    features = {}
 
    # URL-based features
    urls = re.findall(r'http[s]?://\S+', text)
    features['url_count'] = len(urls)
    features['has_url'] = int(len(urls) > 0)
 
    suspicious_tlds = ['.xyz', '.tk', '.info', '.net', '.club', '.online', '.site']
    features['suspicious_tld'] = int(any(tld in text.lower() for tld in suspicious_tlds))
 
    features['ip_in_url'] = int(bool(re.search(r'http[s]?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', text)))
    features['url_has_at'] = int('@' in ' '.join(urls))
    features['long_url'] = int(any(len(u) > 75 for u in urls))
    features['url_has_numbers'] = int(bool(re.search(r'http\S*\d{4,}\S*', text)))
 
    # Urgency / manipulation keywords
    urgency_words = ['urgent', 'immediately', 'alert', 'suspended', 'expire', 'verify',
                     'confirm', 'limited', 'warning', 'action required', 'final notice',
                     'account locked', 'unusual activity', 'winner', 'selected']
    lower = text.lower()
    features['urgency_score'] = sum(1 for w in urgency_words if w in lower)
    features['has_urgent'] = int(features['urgency_score'] > 0)
 
    # Monetary bait
    features['monetary_bait'] = int(bool(re.search(r'\$[\d,]+|\£[\d,]+|free|prize|reward|gift', lower)))
 
    # Structural features
    features['text_length'] = len(text)
    features['caps_ratio'] = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    features['exclamation_count'] = text.count('!')
    features['question_count'] = text.count('?')
    features['has_html'] = int(bool(re.search(r'<[a-z]+>', lower)))
 
    # Sender manipulation signals
    features['impersonates_brand'] = int(bool(re.search(
        r'paypal|amazon|apple|microsoft|google|facebook|netflix|bank|irs|fedex|ups|instagram',
        lower
    )))
 
    return features
 
# Build feature matrix
feature_dicts = df['text'].apply(extract_features)
feature_df = pd.DataFrame(list(feature_dicts))
 
print("=" * 60)
print("  PHISHING EMAIL DETECTION MODEL")
print("=" * 60)
print(f"\nDataset: {len(df)} emails ({df['label'].sum()} phishing, {(df['label']==0).sum()} safe)")
print(f"Features engineered: {feature_df.shape[1]} structural/URL features")
 
# ─────────────────────────────────────────────
# 3. TRAIN / TEST SPLIT
# ─────────────────────────────────────────────
 
X_text = df['text']
X_struct = feature_df.values
y = df['label']
 
X_text_train, X_text_test, X_struct_train, X_struct_test, y_train, y_test = train_test_split(
    X_text, X_struct, y, test_size=0.25, random_state=42, stratify=y
)
 
# ─────────────────────────────────────────────
# 4. TF-IDF + STRUCTURAL FEATURE FUSION
# ─────────────────────────────────────────────
 
tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=3000,
    sublinear_tf=True,
    stop_words='english'
)
 
X_tfidf_train = tfidf.fit_transform(X_text_train)
X_tfidf_test  = tfidf.transform(X_text_test)
 
scaler = StandardScaler()
X_struct_train_scaled = scaler.fit_transform(X_struct_train)
X_struct_test_scaled  = scaler.transform(X_struct_test)
 
X_train_combined = hstack([X_tfidf_train, csr_matrix(X_struct_train_scaled)])
X_test_combined  = hstack([X_tfidf_test,  csr_matrix(X_struct_test_scaled)])
 
# ─────────────────────────────────────────────
# 5. MODEL TRAINING & COMPARISON
# ─────────────────────────────────────────────
 
models = {
    'Random Forest':          RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced'),
    'Gradient Boosting':      GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, random_state=42),
    'Logistic Regression':    LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced', random_state=42),
}
 
results = {}
print("\n--- Model Comparison ---")
for name, model in models.items():
    model.fit(X_train_combined, y_train)
    y_pred = model.predict(X_test_combined)
    acc  = accuracy_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, model.predict_proba(X_test_combined)[:, 1])
    cv   = cross_val_score(model, X_train_combined, y_train, cv=5, scoring='accuracy').mean()
    results[name] = {'model': model, 'accuracy': acc, 'auc': auc, 'cv': cv, 'y_pred': y_pred}
    print(f"  {name:<25} Acc: {acc:.4f}  AUC: {auc:.4f}  CV: {cv:.4f}")
 
# Pick best model
best_name = max(results, key=lambda k: results[k]['auc'])
best = results[best_name]
best_model = best['model']
y_pred_best = best['y_pred']
y_proba_best = best_model.predict_proba(X_test_combined)[:, 1]
 
print(f"\n✅ Best Model: {best_name} (AUC = {best['auc']:.4f})")
 
# ─────────────────────────────────────────────
# 6. DETAILED REPORT
# ─────────────────────────────────────────────
 
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred_best, target_names=['Safe', 'Phishing']))
 
cm = confusion_matrix(y_test, y_pred_best)
tn, fp, fn, tp = cm.ravel()
print(f"Confusion Matrix:")
print(f"  True Negatives  (Safe → Safe):       {tn}")
print(f"  False Positives (Safe → Phishing):   {fp}")
print(f"  False Negatives (Phishing → Safe):   {fn}")
print(f"  True Positives  (Phishing → Phish):  {tp}")
 
# ─────────────────────────────────────────────
# 7. VISUALIZATION
# ─────────────────────────────────────────────
 
fig = plt.figure(figsize=(18, 13))
fig.patch.set_facecolor('#0f1117')
 
DARK   = '#0f1117'
CARD   = '#1a1d2e'
ACCENT = '#e63946'
GREEN  = '#2ec4b6'
YELLOW = '#f4a261'
TEXT   = '#e0e0e0'
GRID   = '#2a2d3e'
 
ax_title = fig.add_axes([0, 0.93, 1, 0.07])
ax_title.set_facecolor(DARK)
ax_title.axis('off')
ax_title.text(0.5, 0.5, '🔐 Phishing Email Detection Model — Results',
              ha='center', va='center', fontsize=18, fontweight='bold',
              color=TEXT, fontfamily='monospace')
 
# ── Panel 1: Confusion Matrix ──────────────────
ax1 = fig.add_axes([0.04, 0.52, 0.28, 0.36])
ax1.set_facecolor(CARD)
colors = np.array([[GREEN, ACCENT], [YELLOW, GREEN]])
alphas = [[0.25, 0.6], [0.6, 0.25]]
for i in range(2):
    for j in range(2):
        c = ACCENT if (i == 0 and j == 1) or (i == 1 and j == 0) else GREEN
        rect = plt.Rectangle([j, 1-i], 1, 1, color=c, alpha=alphas[i][j])
        ax1.add_patch(rect)
        ax1.text(j + 0.5, 1.5 - i, str(cm[i, j]),
                 ha='center', va='center', fontsize=28, fontweight='bold',
                 color='white')
        label = ['True Neg', 'False Pos', 'False Neg', 'True Pos'][i*2+j]
        ax1.text(j + 0.5, 1.5 - i - 0.3, label,
                 ha='center', va='center', fontsize=8, color=TEXT, alpha=0.7)
 
ax1.set_xlim(0, 2); ax1.set_ylim(0, 2)
ax1.set_xticks([0.5, 1.5]); ax1.set_xticklabels(['Predicted Safe', 'Predicted Phish'], color=TEXT, fontsize=9)
ax1.set_yticks([0.5, 1.5]); ax1.set_yticklabels(['Phishing', 'Safe'], color=TEXT, fontsize=9)
ax1.tick_params(colors=TEXT)
for spine in ax1.spines.values(): spine.set_color(GRID)
ax1.set_title('Confusion Matrix', color=TEXT, fontsize=12, fontweight='bold', pad=10)
 
# ── Panel 2: Model Accuracy Comparison ────────
ax2 = fig.add_axes([0.38, 0.52, 0.26, 0.36])
ax2.set_facecolor(CARD)
names  = list(results.keys())
short  = ['Random\nForest', 'Gradient\nBoosting', 'Logistic\nRegression']
accs   = [results[n]['accuracy'] for n in names]
aucs   = [results[n]['auc'] for n in names]
x = np.arange(len(names))
w = 0.35
b1 = ax2.bar(x - w/2, accs, w, color=GREEN,  alpha=0.85, label='Accuracy')
b2 = ax2.bar(x + w/2, aucs, w, color=ACCENT, alpha=0.85, label='AUC-ROC')
for bar in list(b1) + list(b2):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f'{bar.get_height():.2f}', ha='center', va='bottom', color=TEXT, fontsize=8)
ax2.set_ylim(0.5, 1.08)
ax2.set_xticks(x); ax2.set_xticklabels(short, color=TEXT, fontsize=8)
ax2.set_facecolor(CARD)
ax2.tick_params(colors=TEXT)
ax2.set_ylabel('Score', color=TEXT, fontsize=9)
ax2.yaxis.set_tick_params(labelcolor=TEXT)
for spine in ax2.spines.values(): spine.set_color(GRID)
ax2.yaxis.grid(True, color=GRID, linewidth=0.5)
ax2.set_axisbelow(True)
ax2.legend(facecolor=DARK, labelcolor=TEXT, fontsize=8, loc='lower right')
ax2.set_title('Model Comparison', color=TEXT, fontsize=12, fontweight='bold', pad=10)
 
# ── Panel 3: ROC Curve ─────────────────────────
ax3 = fig.add_axes([0.70, 0.52, 0.26, 0.36])
ax3.set_facecolor(CARD)
fpr, tpr, _ = roc_curve(y_test, y_proba_best)
ax3.plot([0,1],[0,1], color=GRID, lw=1.5, linestyle='--', label='Random')
ax3.plot(fpr, tpr, color=ACCENT, lw=2.5, label=f'Model (AUC={best["auc"]:.3f})')
ax3.fill_between(fpr, tpr, alpha=0.15, color=ACCENT)
ax3.set_xlabel('False Positive Rate', color=TEXT, fontsize=9)
ax3.set_ylabel('True Positive Rate', color=TEXT, fontsize=9)
ax3.tick_params(colors=TEXT)
for spine in ax3.spines.values(): spine.set_color(GRID)
ax3.yaxis.grid(True, color=GRID, linewidth=0.5)
ax3.xaxis.grid(True, color=GRID, linewidth=0.5)
ax3.set_axisbelow(True)
ax3.legend(facecolor=DARK, labelcolor=TEXT, fontsize=8)
ax3.set_title('ROC Curve', color=TEXT, fontsize=12, fontweight='bold', pad=10)
 
# ── Panel 4: Top Features ──────────────────────
ax4 = fig.add_axes([0.04, 0.08, 0.44, 0.36])
ax4.set_facecolor(CARD)
if hasattr(best_model, 'feature_importances_'):
    feat_names = tfidf.get_feature_names_out().tolist() + feature_df.columns.tolist()
    importances = best_model.feature_importances_
    top_idx = np.argsort(importances)[-18:]
    top_vals = importances[top_idx]
    top_lbls = [feat_names[i] if i < len(feat_names) else f'feat_{i}' for i in top_idx]
    bar_colors = [ACCENT if v > np.percentile(top_vals, 60) else GREEN for v in top_vals]
    bars = ax4.barh(range(len(top_vals)), top_vals, color=bar_colors, alpha=0.85)
    ax4.set_yticks(range(len(top_vals)))
    ax4.set_yticklabels(top_lbls, color=TEXT, fontsize=8)
    ax4.tick_params(colors=TEXT)
    for spine in ax4.spines.values(): spine.set_color(GRID)
    ax4.xaxis.grid(True, color=GRID, linewidth=0.5)
    ax4.set_axisbelow(True)
    ax4.set_xlabel('Importance', color=TEXT, fontsize=9)
    red_p  = mpatches.Patch(color=ACCENT, label='High importance')
    green_p = mpatches.Patch(color=GREEN, label='Medium importance')
    ax4.legend(handles=[red_p, green_p], facecolor=DARK, labelcolor=TEXT, fontsize=8)
ax4.set_title('Top 18 Feature Importances', color=TEXT, fontsize=12, fontweight='bold', pad=10)
 
# ── Panel 5: Score Metrics ─────────────────────
ax5 = fig.add_axes([0.54, 0.08, 0.42, 0.36])
ax5.set_facecolor(CARD)
ax5.axis('off')
 
report = classification_report(y_test, y_pred_best, target_names=['Safe', 'Phishing'], output_dict=True)
metrics_data = [
    ('Accuracy',                f"{best['accuracy']*100:.1f}%",  GREEN),
    ('AUC-ROC',                 f"{best['auc']:.4f}",            GREEN),
    ('CV Score (5-fold)',        f"{best['cv']*100:.1f}%",        GREEN),
    ('Precision — Phishing',    f"{report['Phishing']['precision']:.4f}", YELLOW),
    ('Recall — Phishing',       f"{report['Phishing']['recall']:.4f}",    YELLOW),
    ('F1-Score — Phishing',     f"{report['Phishing']['f1-score']:.4f}",  YELLOW),
    ('Precision — Safe',        f"{report['Safe']['precision']:.4f}",     GREEN),
    ('Recall — Safe',           f"{report['Safe']['recall']:.4f}",        GREEN),
    ('False Positive Rate',     f"{fp/(fp+tn):.4f}",             ACCENT),
    ('False Negative Rate',     f"{fn/(fn+tp):.4f}",             ACCENT),
]
 
ax5.text(0.5, 0.97, f'Best Model: {best_name}', ha='center', va='top',
         fontsize=11, fontweight='bold', color=ACCENT,
         transform=ax5.transAxes, fontfamily='monospace')
 
for i, (label, val, col) in enumerate(metrics_data):
    y_pos = 0.87 - i * 0.088
    ax5.text(0.05, y_pos, label, ha='left', va='center',
             fontsize=9, color=TEXT, transform=ax5.transAxes)
    ax5.text(0.95, y_pos, val, ha='right', va='center',
             fontsize=9.5, fontweight='bold', color=col,
             transform=ax5.transAxes, fontfamily='monospace')
    line = plt.Line2D([0.03, 0.97], [y_pos - 0.035, y_pos - 0.035],
                      color=GRID, linewidth=0.5, transform=ax5.transAxes)
    ax5.add_line(line)
 
ax5.set_title('Performance Metrics Summary', color=TEXT, fontsize=12, fontweight='bold',
              pad=10, x=0.5, y=1.02, transform=ax5.transAxes)
 
plt.savefig('/mnt/user-data/outputs/phishing_detection_results.png',
            dpi=150, bbox_inches='tight', facecolor=DARK)
print("\n✅ Visualization saved.")
 
# ─────────────────────────────────────────────
# 8. LIVE PREDICTION DEMO
# ─────────────────────────────────────────────
 
def predict_email(text):
    tfidf_feat  = tfidf.transform([text])
    struct_feat = scaler.transform([list(extract_features(text).values())])
    combined    = hstack([tfidf_feat, csr_matrix(struct_feat)])
    label = best_model.predict(combined)[0]
    proba = best_model.predict_proba(combined)[0]
    return ('🚨 PHISHING' if label == 1 else '✅ SAFE'), proba[1]
 
test_cases = [
    "URGENT: Your account will be suspended! Click http://secure-verify-login.xyz/confirm now!",
    "Hi team, the Q4 review meeting is scheduled for Friday at 3 PM. Please come prepared.",
    "You've been selected as a lucky winner! Claim $10,000 at http://prize-winner.tk/claim",
    "Your GitHub Actions workflow completed successfully on branch main.",
]
 
print("\n--- Live Prediction Demo ---")
for email in test_cases:
    result, confidence = predict_email(email)
    preview = email[:65] + '...' if len(email) > 65 else email
    print(f"\n  Email  : {preview}")
    print(f"  Result : {result}  (Phishing confidence: {confidence:.2%})")
 
print("\n" + "="*60)
print("  Model training and evaluation complete!")
print("="*60)