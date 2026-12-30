-- Store Drive file IDs for remote CUDA training bundles/scripts and target CUDA host.

ALTER TABLE admin_training_version_table
    ADD COLUMN drive_bundle_file_id VARCHAR(255) NULL AFTER cloud_bundle_path,
    ADD COLUMN drive_script_file_id VARCHAR(255) NULL AFTER drive_bundle_file_id,
    ADD COLUMN remote_cuda_host VARCHAR(128) NULL AFTER drive_script_file_id;
