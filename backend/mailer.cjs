const nodemailer = require('nodemailer');
const fs = require('fs');
const path = require('path');

// Load environment variables from backend/.env
function loadEnv() {
  const envPath = path.resolve(__dirname, '.env');
  if (fs.existsSync(envPath)) {
    const lines = fs.readFileSync(envPath, 'utf8').split(/\r?\n/);
    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith('#')) continue;
      const eqIdx = trimmed.indexOf('=');
      if (eqIdx !== -1) {
        const key = trimmed.slice(0, eqIdx).trim();
        let val = trimmed.slice(eqIdx + 1).trim();
        if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) {
          val = val.slice(1, -1);
        }
        process.env[key] = val;
      }
    }
  }
}

loadEnv();

async function main() {
  let input = '';
  try {
    input = fs.readFileSync(0, 'utf8');
  } catch (err) {
    console.error(JSON.stringify({ success: false, error: 'Failed to read stdin: ' + err.message }));
    process.exit(1);
  }

  if (!input.trim()) {
    console.error(JSON.stringify({ success: false, error: 'No payload received via stdin' }));
    process.exit(1);
  }

  const { to, subject, text, html } = JSON.parse(input);

  const host = (process.env.SMTP_HOST || 'smtp.gmail.com').trim();
  const port = parseInt(process.env.SMTP_PORT || '587', 10);
  const user = (process.env.SMTP_USER || '').trim();
  const pass = (process.env.SMTP_PASSWORD || '').replace(/\s+/g, '');
  const from = (process.env.SMTP_FROM || user || 'noreply@wiitronics.com').trim();

  if (!host || !user || !pass) {
    console.error(JSON.stringify({ success: false, error: 'SMTP credentials missing in .env' }));
    process.exit(1);
  }

  const transporter = nodemailer.createTransport({
    host,
    port,
    secure: port === 465,
    auth: {
      user,
      pass,
    },
    tls: {
      rejectUnauthorized: false,
    },
    connectionTimeout: 5000,
    greetingTimeout: 5000,
    socketTimeout: 5000,
  });

  try {
    const info = await transporter.sendMail({
      from: `Wiitronics Workspace <${from}>`,
      to,
      subject,
      text,
      html,
    });

    console.log(JSON.stringify({ success: true, messageId: info.messageId }));
  } catch (err) {
    console.error(JSON.stringify({ success: false, error: err.message || String(err) }));
    process.exit(1);
  }
}

main();
