-- Add output_format, color_mode, persistent live_log, and remote_pid for nohup CUDA tracking.

ALTER TABLE admin_training_version_table
    ADD COLUMN output_format VARCHAR(32) NOT NULL DEFAULT 'pt' AFTER precision_mode,
    ADD COLUMN color_mode VARCHAR(32) NOT NULL DEFAULT 'rgb' AFTER output_format,
    ADD COLUMN live_log LONGTEXT NULL AFTER error_message,
    ADD COLUMN remote_pid INT NULL AFTER remote_cuda_host;
