
-- 1. DATABASE CREATION

CREATE DATABASE IF NOT EXISTS workplace_safety;
USE workplace_safety;




USE workplace_safety;

-- 1. Admin Users
CREATE TABLE IF NOT EXISTS admin_users (
    admin_id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(50) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    role ENUM('Admin','Supervisor') DEFAULT 'Admin',
    email VARCHAR(100)
);

-- 2. Cameras
CREATE TABLE IF NOT EXISTS cameras (
    camera_id INT AUTO_INCREMENT PRIMARY KEY,
    camera_name VARCHAR(80) NOT NULL,
    source_url VARCHAR(255) NOT NULL,
    location VARCHAR(100)
);

-- 3. Restricted Zones
CREATE TABLE IF NOT EXISTS restricted_zones (
    zone_id INT AUTO_INCREMENT PRIMARY KEY,
    camera_id INT NOT NULL,
    zone_type ENUM(
        'Restricted','Danger','Clearance','Operator','Guard'
    ) NOT NULL,
    polygon_json TEXT NOT NULL,
    FOREIGN KEY (camera_id)
        REFERENCES cameras(camera_id) ON DELETE CASCADE
);

-- 4. Video Uploads
CREATE TABLE IF NOT EXISTS video_uploads (
    video_id INT AUTO_INCREMENT PRIMARY KEY,
    admin_id INT NOT NULL,
    file_path VARCHAR(255) NOT NULL,
    uploaded_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    status ENUM(
        'Pending','Processing','Completed','Failed'
    ) DEFAULT 'Pending',
    FOREIGN KEY (admin_id)
        REFERENCES admin_users(admin_id)
);

-- 5. Violation Types
CREATE TABLE IF NOT EXISTS violation_types (
    type_id INT AUTO_INCREMENT PRIMARY KEY,
    type_name VARCHAR(80) NOT NULL,
    category ENUM('PPE','Machine','Operator') NOT NULL,
    severity ENUM('Low','Medium','High') DEFAULT 'Medium'
);

-- 6. Violations
CREATE TABLE IF NOT EXISTS violations (
    violation_id INT AUTO_INCREMENT PRIMARY KEY,
    type_id INT NOT NULL,
    camera_id INT NULL,
    video_id INT NULL,
    detected_at DATETIME NOT NULL,
    frame_time TIME NULL,
    track_id INT NULL,
    confidence DECIMAL(4,3) NOT NULL,
    snapshot_path VARCHAR(255),
    FOREIGN KEY (type_id)
        REFERENCES violation_types(type_id),
    FOREIGN KEY (camera_id)
        REFERENCES cameras(camera_id) ON DELETE SET NULL,
    FOREIGN KEY (video_id)
        REFERENCES video_uploads(video_id) ON DELETE SET NULL
);

-- 7. Alerts
CREATE TABLE IF NOT EXISTS alerts (
    alert_id INT AUTO_INCREMENT PRIMARY KEY,
    violation_id INT NOT NULL,
    alert_time DATETIME DEFAULT CURRENT_TIMESTAMP,
    channel ENUM('Dashboard','Sound','Email') NOT NULL,
    status ENUM('New','Acknowledged') DEFAULT 'New',
    FOREIGN KEY (violation_id)
        REFERENCES violations(violation_id) ON DELETE CASCADE
);

-- Optional: Monitoring Statistics
CREATE TABLE IF NOT EXISTS monitoring_stats (
    stat_id INT AUTO_INCREMENT PRIMARY KEY,
    camera_id INT NULL,
    video_id INT NULL,
    stat_date DATE NOT NULL,
    workers_seen INT NOT NULL,
    workers_violating INT NOT NULL
);


USE workplace_safety;


INSERT INTO violation_types
(type_name, category, severity)
VALUES
('No Helmet', 'PPE', 'High'),
('No Helmet', 'PPE', 'High'),
('No Vest', 'PPE', 'Medium'),
('No Gloves', 'PPE', 'Medium'),
('No Apron', 'PPE', 'Low'),
('Guard Open', 'Machine', 'High'),
('Emergency Stop Obstructed', 'Machine', 'High'),
('Machine Unattended', 'Machine', 'Medium'),
('Restricted Zone Entry', 'Operator', 'High'),
('Hand In Danger Zone', 'Operator', 'High'),
('Operating Without PPE', 'Operator', 'High');


SELECT * FROM violation_types;

SHOW CREATE TABLE cameras;

SHOW CREATE TABLE restricted_zones;

SHOW CREATE TABLE violations;

SHOW CREATE TABLE alerts;

SHOW CREATE TABLE violation_types;

SELECT * FROM violation_types;


SELECT * FROM violations
ORDER BY violation_id DESC;

DESCRIBE video_uploads;

SELECT * FROM video_uploads
ORDER BY video_id DESC;

SELECT * FROM violation_types;


SELECT type_name, COUNT(*) AS copies
FROM violation_types
GROUP BY type_name
HAVING COUNT(*) > 1;

SELECT type_id, type_name, category, severity
FROM violation_types
ORDER BY type_name, type_id;


USE workplace_safety;

INSERT INTO violation_types (type_name, category, severity)
SELECT 'No Boots', 'PPE', 'Medium' FROM DUAL
WHERE NOT EXISTS (
    SELECT 1 FROM violation_types WHERE type_name = 'No Boots'
);

INSERT INTO violation_types (type_name, category, severity)
SELECT 'No Goggles', 'PPE', 'Medium' FROM DUAL
WHERE NOT EXISTS (
    SELECT 1 FROM violation_types WHERE type_name = 'No Goggles'
);


CREATE TABLE IF NOT EXISTS shifts (
    shift_id INT AUTO_INCREMENT PRIMARY KEY,
    shift_name VARCHAR(40) NOT NULL,
    start_time TIME NOT NULL,
    end_time TIME NOT NULL,
    UNIQUE KEY uq_shift_name (shift_name)
);

INSERT INTO shifts (shift_name, start_time, end_time)
SELECT * FROM (
    SELECT 'Morning' AS shift_name, '06:00:00' AS start_time, '14:00:00' AS end_time
    UNION ALL SELECT 'Afternoon', '14:00:00', '22:00:00'
    UNION ALL SELECT 'Night', '22:00:00', '06:00:00'
) AS defaults
WHERE NOT EXISTS (SELECT 1 FROM shifts);