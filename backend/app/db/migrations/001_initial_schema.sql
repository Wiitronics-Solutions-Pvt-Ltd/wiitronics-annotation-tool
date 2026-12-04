-- Initial Wiitronics Annotation Tool MySQL Schema Migration
-- Safe to run on an empty database or an existing database.

CREATE TABLE IF NOT EXISTS schema_migrations (
    version VARCHAR(128) NOT NULL PRIMARY KEY,
    applied_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS user_table (
    user_id INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(50) NOT NULL UNIQUE,
    email VARCHAR(255) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_login TIMESTAMP NULL DEFAULT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS user_sessions (
    session_id BIGINT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    session_id_hash CHAR(64) NOT NULL UNIQUE,
    user_id INT NOT NULL,
    expires_at DATETIME(6) NOT NULL,
    revoked_at DATETIME(6) NULL DEFAULT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_user_sessions_user (user_id),
    CONSTRAINT fk_user_sessions_user
        FOREIGN KEY (user_id) REFERENCES user_table (user_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS admin_table (
    admin_id INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(50) NOT NULL UNIQUE,
    email VARCHAR(255) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_login TIMESTAMP NULL DEFAULT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS admin_sessions (
    session_id BIGINT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    session_id_hash CHAR(64) NOT NULL UNIQUE,
    admin_id INT NOT NULL,
    expires_at DATETIME(6) NOT NULL,
    revoked_at DATETIME(6) NULL DEFAULT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_admin_sessions_admin (admin_id),
    CONSTRAINT fk_admin_sessions_admin
        FOREIGN KEY (admin_id) REFERENCES admin_table (admin_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS admin_project_table (
    admin_project_id INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    project_code VARCHAR(64) NOT NULL UNIQUE,
    created_by_admin_id INT NULL,
    project_name VARCHAR(255) NOT NULL,
    project_type VARCHAR(64) NOT NULL,
    class_type VARCHAR(255) NOT NULL,
    storage_path VARCHAR(512) NULL,
    total_images INT NOT NULL DEFAULT 0,
    status VARCHAR(50) NOT NULL DEFAULT 'created',
    project_classes LONGTEXT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS admin_dataset_table (
    admin_dataset_id INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    admin_project_id INT NOT NULL,
    dataset_code VARCHAR(64) NOT NULL,
    dataset_name VARCHAR(255) NOT NULL,
    upload_type VARCHAR(64) NOT NULL,
    storage_path VARCHAR(512) NULL,
    original_filename VARCHAR(255) NULL,
    file_count INT NOT NULL DEFAULT 0,
    storage_bytes BIGINT NOT NULL DEFAULT 0,
    status VARCHAR(50) NOT NULL DEFAULT 'ready',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_admin_dataset_project (admin_project_id),
    CONSTRAINT fk_admin_dataset_project
        FOREIGN KEY (admin_project_id) REFERENCES admin_project_table (admin_project_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS admin_project_image_table (
    image_id INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    admin_project_id INT NOT NULL,
    admin_dataset_id INT NOT NULL,
    drive_file_id VARCHAR(255) NOT NULL,
    filename VARCHAR(255) NOT NULL,
    sequence_no INT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_admin_project_drive (admin_project_id, drive_file_id),
    INDEX idx_admin_project_seq (admin_project_id, sequence_no),
    CONSTRAINT fk_admin_proj_img_project
        FOREIGN KEY (admin_project_id) REFERENCES admin_project_table (admin_project_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS admin_project_assignment_table (
    assignment_id INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    admin_project_id INT NOT NULL,
    user_id INT NOT NULL,
    start_sequence INT NOT NULL,
    end_sequence INT NOT NULL,
    assigned_by_admin_id INT NULL,
    status VARCHAR(50) NOT NULL DEFAULT 'assigned',
    allocated_count INT NOT NULL DEFAULT 0,
    released_count INT NOT NULL DEFAULT 0,
    assigned_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_assign_project_user (admin_project_id, user_id),
    CONSTRAINT fk_assign_project
        FOREIGN KEY (admin_project_id) REFERENCES admin_project_table (admin_project_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS admin_annotation_session_table (
    admin_session_id INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    admin_project_id INT NOT NULL,
    user_id INT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_admin_ann_session (admin_project_id, user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS admin_annotation_image_table (
    admin_annotation_image_id INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    admin_project_id INT NOT NULL,
    image_id INT NOT NULL,
    user_id INT NOT NULL,
    assignment_id INT NOT NULL,
    status VARCHAR(50) NOT NULL DEFAULT 'pending',
    annotation_count INT NOT NULL DEFAULT 0,
    started_at TIMESTAMP NULL DEFAULT NULL,
    completed_at TIMESTAMP NULL DEFAULT NULL,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_admin_ann_img_lookup (admin_project_id, user_id, image_id),
    INDEX idx_admin_ann_img_assign (assignment_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS admin_image_annotation_table (
    admin_annotation_id INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    admin_annotation_image_id INT NOT NULL,
    admin_project_id INT NOT NULL,
    image_id INT NOT NULL,
    user_id INT NOT NULL,
    class_id INT NOT NULL DEFAULT 0,
    shape_type VARCHAR(50) NOT NULL,
    coordinates LONGTEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_admin_img_ann_lookup (admin_project_id, image_id, user_id),
    INDEX idx_admin_img_ann_parent (admin_annotation_image_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS PROJECT_TABLE (
    project_id INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    project_code VARCHAR(64) NULL,
    username VARCHAR(50) NULL,
    project_name VARCHAR(255) NOT NULL,
    project_type VARCHAR(64) NOT NULL,
    class_type VARCHAR(255) NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    status VARCHAR(50) NOT NULL DEFAULT 'created',
    dataset_upload_type VARCHAR(64) NULL,
    dataset_storage_path VARCHAR(512) NULL,
    dataset_original_filename VARCHAR(255) NULL,
    dataset_file_count INT NOT NULL DEFAULT 0,
    dataset_storage_bytes BIGINT NOT NULL DEFAULT 0,
    dataset_status VARCHAR(50) NULL,
    INDEX idx_project_user (user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS DATASET_TABLE (
    dataset_id INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    project_id INT NOT NULL,
    user_id INT NOT NULL,
    dataset_code VARCHAR(64) NULL,
    dataset_name VARCHAR(255) NOT NULL,
    storage_path VARCHAR(512) NULL,
    file_count INT NOT NULL DEFAULT 0,
    storage_bytes BIGINT NOT NULL DEFAULT 0,
    status VARCHAR(50) NOT NULL DEFAULT 'ready',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_dataset_project_user (project_id, user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS PROJECT_ANNOTATION_CLASSES (
    class_id INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    project_id INT NOT NULL,
    user_id INT NOT NULL,
    class_name VARCHAR(255) NOT NULL,
    class_index INT NOT NULL,
    UNIQUE KEY uq_proj_user_class_idx (project_id, user_id, class_index)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS ANNOTATION_SESSION_TABLE (
    annotation_session_id INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    project_id INT NOT NULL,
    user_id INT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_ann_sess (project_id, user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS ANNOTATION_IMAGE_TABLE (
    annotation_image_id INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    project_id INT NOT NULL,
    user_id INT NOT NULL,
    drive_file_id VARCHAR(255) NOT NULL,
    filename VARCHAR(255) NOT NULL,
    status VARCHAR(50) NOT NULL DEFAULT 'unannotated',
    annotation_count INT NOT NULL DEFAULT 0,
    UNIQUE KEY uq_ann_img (project_id, user_id, drive_file_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS IMAGE_ANNOTATION_TABLE (
    annotation_id INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    annotation_image_id INT NOT NULL,
    project_id INT NOT NULL,
    user_id INT NOT NULL,
    class_id INT NOT NULL DEFAULT 0,
    shape_type VARCHAR(50) NOT NULL,
    coordinates LONGTEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_img_ann_lookup (annotation_image_id, project_id, user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
