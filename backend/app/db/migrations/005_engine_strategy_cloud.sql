-- Extend training versions with engine/license choice, baseline/incremental tracking,
-- cloud execution support, and full artifact Drive IDs (best, last, log, excel, onnx).

ALTER TABLE admin_training_version_table
    ADD COLUMN engine_type VARCHAR(32) NOT NULL DEFAULT 'ultralytics' AFTER version_tag,
    ADD COLUMN training_mode VARCHAR(32) NOT NULL DEFAULT 'baseline' AFTER engine_type,
    ADD COLUMN parent_version_id BIGINT NULL DEFAULT NULL AFTER training_mode,
    ADD COLUMN cumulative_images INT NOT NULL DEFAULT 0 AFTER new_images_count,
    ADD COLUMN drive_last_model_file_id VARCHAR(255) NULL AFTER drive_model_file_id,
    ADD COLUMN drive_log_file_id VARCHAR(255) NULL AFTER drive_last_model_file_id,
    ADD COLUMN drive_excel_file_id VARCHAR(255) NULL AFTER drive_classes_file_id,
    ADD COLUMN drive_onnx_file_id VARCHAR(255) NULL AFTER drive_excel_file_id,
    ADD COLUMN local_last_weights_path VARCHAR(512) NULL AFTER local_weights_path,
    ADD COLUMN local_log_path VARCHAR(512) NULL AFTER local_last_weights_path,
    ADD COLUMN local_excel_path VARCHAR(512) NULL AFTER local_log_path,
    ADD COLUMN cloud_bundle_path VARCHAR(512) NULL AFTER local_excel_path;
