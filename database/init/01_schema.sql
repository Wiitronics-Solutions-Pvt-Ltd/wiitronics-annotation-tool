-- Wiitronics Annotation Tool - Common MySQL Schema
-- Run as root on the target MySQL server (e.g., Jetson or local MySQL)

CREATE DATABASE IF NOT EXISTS wiitronics_annotation
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

CREATE USER IF NOT EXISTS 'wiitronics_app'@'localhost' IDENTIFIED BY 'wiitro#2026';
CREATE USER IF NOT EXISTS 'wiitronics_app'@'%' IDENTIFIED BY 'wiitro#2026';

GRANT ALL PRIVILEGES ON wiitronics_annotation.* TO 'wiitronics_app'@'localhost';
GRANT ALL PRIVILEGES ON wiitronics_annotation.* TO 'wiitronics_app'@'%';
FLUSH PRIVILEGES;

USE wiitronics_annotation;

CREATE TABLE IF NOT EXISTS admin_table (
  admin_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  username VARCHAR(50) NOT NULL,
  email VARCHAR(254) NOT NULL,
  password_hash VARCHAR(255) NOT NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  last_login TIMESTAMP NULL DEFAULT NULL,
  is_active TINYINT(1) NOT NULL DEFAULT 1,
  PRIMARY KEY (admin_id),
  UNIQUE KEY uq_admin_username (username),
  UNIQUE KEY uq_admin_email (email)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS admin_sessions (
  session_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  session_id_hash CHAR(64) NOT NULL,
  admin_id BIGINT UNSIGNED NOT NULL,
  expires_at DATETIME(6) NOT NULL,
  revoked_at DATETIME(6) NULL DEFAULT NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (session_id),
  UNIQUE KEY uq_admin_session_hash (session_id_hash),
  KEY idx_admin_sessions_admin_id (admin_id),
  KEY idx_admin_sessions_expires_at (expires_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS user_table (
  user_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  username VARCHAR(50) NOT NULL,
  email VARCHAR(254) NOT NULL,
  password_hash VARCHAR(255) NOT NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  last_login TIMESTAMP NULL DEFAULT NULL,
  is_active TINYINT(1) NOT NULL DEFAULT 1,
  PRIMARY KEY (user_id),
  UNIQUE KEY uq_user_username (username),
  UNIQUE KEY uq_user_email (email)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS user_sessions (
  session_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  session_id_hash CHAR(64) NOT NULL,
  user_id BIGINT UNSIGNED NOT NULL,
  expires_at DATETIME(6) NOT NULL,
  revoked_at DATETIME(6) NULL DEFAULT NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (session_id),
  UNIQUE KEY uq_user_session_hash (session_id_hash),
  KEY idx_user_sessions_user_id (user_id),
  KEY idx_user_sessions_expires_at (expires_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS admin_project_table (
  admin_project_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  project_code VARCHAR(80) NOT NULL,
  created_by_admin_id BIGINT UNSIGNED NOT NULL,
  project_name VARCHAR(150) NOT NULL,
  project_type VARCHAR(80) NOT NULL DEFAULT 'object_detection',
  class_type VARCHAR(80) NOT NULL,
  total_images INT UNSIGNED NOT NULL DEFAULT 0,
  storage_path VARCHAR(1000) NULL DEFAULT NULL,
  status ENUM('created','dataset_uploaded','ready_for_annotation','in_progress','completed','archived') NOT NULL DEFAULT 'created',
  created_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  project_classes JSON NULL,
  PRIMARY KEY (admin_project_id),
  UNIQUE KEY uq_admin_project_code (project_code)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS admin_dataset_table (
  admin_dataset_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  admin_project_id BIGINT UNSIGNED NOT NULL,
  dataset_code VARCHAR(100) NOT NULL,
  dataset_name VARCHAR(150) NOT NULL,
  upload_type ENUM('zip','folder','single_file','multiple_files') NOT NULL,
  storage_path VARCHAR(1000) NOT NULL,
  original_filename VARCHAR(255) NULL DEFAULT NULL,
  file_count INT UNSIGNED NOT NULL DEFAULT 0,
  storage_bytes BIGINT UNSIGNED NOT NULL DEFAULT 0,
  status ENUM('uploaded','validating','ready','failed') NOT NULL DEFAULT 'uploaded',
  uploaded_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (admin_dataset_id),
  UNIQUE KEY uq_admin_dataset_code (dataset_code),
  KEY idx_admin_dataset_project_id (admin_project_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS admin_project_image_table (
  image_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  admin_project_id BIGINT UNSIGNED NOT NULL,
  admin_dataset_id BIGINT UNSIGNED NOT NULL,
  drive_file_id VARCHAR(255) NOT NULL,
  filename VARCHAR(255) NOT NULL,
  sequence_no INT UNSIGNED NOT NULL,
  created_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (image_id),
  KEY idx_api_project_id (admin_project_id),
  KEY idx_api_dataset_id (admin_dataset_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS admin_project_assignment_table (
  assignment_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  admin_project_id BIGINT UNSIGNED NOT NULL,
  user_id BIGINT UNSIGNED NOT NULL,
  start_sequence INT UNSIGNED NOT NULL,
  end_sequence INT UNSIGNED NOT NULL,
  assigned_by_admin_id BIGINT UNSIGNED NOT NULL,
  status ENUM('assigned','in_progress','completed','cancelled','closed') NOT NULL DEFAULT 'assigned',
  assigned_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
  allocated_count INT NOT NULL DEFAULT 0,
  released_count INT NOT NULL DEFAULT 0,
  PRIMARY KEY (assignment_id),
  KEY idx_apa_project_id (admin_project_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS admin_annotation_image_table (
  admin_annotation_image_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  admin_project_id BIGINT UNSIGNED NOT NULL,
  image_id BIGINT UNSIGNED NOT NULL,
  user_id BIGINT UNSIGNED NOT NULL,
  status ENUM('pending','in_progress','completed') NULL DEFAULT 'pending',
  annotation_count INT UNSIGNED NULL DEFAULT 0,
  started_at TIMESTAMP NULL DEFAULT NULL,
  completed_at TIMESTAMP NULL DEFAULT NULL,
  created_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  assignment_id INT NULL DEFAULT NULL,
  PRIMARY KEY (admin_annotation_image_id),
  KEY idx_aai_project_id (admin_project_id),
  KEY idx_aai_image_id (image_id),
  KEY idx_aai_user_id (user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS admin_annotation_session_table (
  admin_annotation_session_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  admin_project_id BIGINT UNSIGNED NOT NULL,
  user_id BIGINT UNSIGNED NOT NULL,
  started_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
  completed_at TIMESTAMP NULL DEFAULT NULL,
  status ENUM('active','completed','abandoned') NULL DEFAULT 'active',
  PRIMARY KEY (admin_annotation_session_id),
  KEY idx_aas_project_id (admin_project_id),
  KEY idx_aas_user_id (user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS admin_image_annotation_table (
  admin_annotation_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  admin_annotation_image_id BIGINT UNSIGNED NOT NULL,
  admin_project_id BIGINT UNSIGNED NOT NULL,
  image_id BIGINT UNSIGNED NOT NULL,
  user_id BIGINT UNSIGNED NOT NULL,
  class_id BIGINT UNSIGNED NULL DEFAULT NULL,
  shape_type VARCHAR(50) NOT NULL,
  coordinates JSON NOT NULL,
  created_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (admin_annotation_id),
  KEY idx_aia_annotation_image_id (admin_annotation_image_id),
  KEY idx_aia_project_id (admin_project_id),
  KEY idx_aia_image_id (image_id),
  KEY idx_aia_user_id (user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
