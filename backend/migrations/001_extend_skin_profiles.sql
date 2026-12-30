-- Run once against clevaskin_db before starting the updated backend.
-- Existing profile_id/profile_name/allergens data is preserved.
use clevaskin_db;
ALTER TABLE skin_profiles
    ADD COLUMN skin_type VARCHAR(30) NULL,
    ADD COLUMN primary_concern VARCHAR(50) NULL,
    ADD COLUMN secondary_concerns JSON NULL,
    ADD COLUMN sensitivity VARCHAR(20) NULL,
    ADD COLUMN profile_version VARCHAR(30) NOT NULL DEFAULT 'mapping_v1',
    ADD COLUMN profile_mapping_note TEXT NULL;

-- Backfill the new JSON column for existing rows.
UPDATE skin_profiles SET secondary_concerns = JSON_ARRAY() WHERE secondary_concerns IS NULL;
ALTER TABLE skin_profiles
    MODIFY COLUMN secondary_concerns JSON NOT NULL;
