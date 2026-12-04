-- Optional DBA bootstrap script when setting up a fresh MySQL instance.
-- Allows your backend container or local host to connect via both 'localhost' and '%'.
-- Replace DB_USER / DB_PASSWORD / DB_NAME values before running on a brand-new MySQL server.

-- CREATE DATABASE IF NOT EXISTS wiitronics_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
-- CREATE USER IF NOT EXISTS 'wiitronics'@'localhost' IDENTIFIED BY 'your_password';
-- CREATE USER IF NOT EXISTS 'wiitronics'@'%' IDENTIFIED BY 'your_password';
-- GRANT ALL PRIVILEGES ON wiitronics_db.* TO 'wiitronics'@'localhost';
-- GRANT ALL PRIVILEGES ON wiitronics_db.* TO 'wiitronics'@'%';
-- FLUSH PRIVILEGES;
