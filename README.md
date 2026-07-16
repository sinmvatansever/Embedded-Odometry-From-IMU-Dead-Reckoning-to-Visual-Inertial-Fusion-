# Embedded-Odometry-From-IMU-Dead-Reckoning-to-Visual-Inertial-Fusion-
A real-time embedded odometry system combining STM32 IMU dead reckoning and camera-based visual odometry on a Jetson Nano, with weighted sensor fusion, drift analysis, trajectory tracking, and a Flask monitoring dashboard.


This project develops a real-time odometry system for a ground robot using an STM32F3Discovery board, a Jetson Nano, and a Raspberry Pi camera.

The objective is to estimate the robot’s position and orientation in environments where GPS is unavailable. Two independent motion-estimation pipelines are implemented: IMU dead reckoning and camera-based visual odometry. Their outputs are then combined using a lightweight weighted-fusion method.

**System Architecture**
The system contains three main hardware components:

STM32F3Discovery: Acquires accelerometer, gyroscope, and magnetometer measurements.
Jetson Nano: Processes IMU data, camera frames, sensor fusion, visualisation, and logging.
Raspberry Pi Camera: Provides the image stream used for visual motion estimation.

The application uses separate processing threads for the IMU, visual odometry, and fusion pipelines, allowing the components to operate concurrently.

**IMU Dead Reckoning**

The STM32 sends timestamped accelerometer, gyroscope, and magnetometer measurements to the Jetson Nano through a serial connection at 115200 baud.

At startup, the robot must remain stationary while the system collects calibration samples. These measurements are used to estimate sensor biases and noise levels.

The IMU-processing pipeline includes:

Accelerometer and gyroscope bias calibration

Exponential moving average filtering

Accelerometer-based roll and pitch estimation

Complementary filtering for roll and pitch

Tilt-compensated magnetometer heading

Gyroscope and magnetometer yaw fusion

Body-to-world acceleration transformation

Acceleration and gyroscope deadbands

Stationary-state detection

Zero-velocity updates

Kalman-based position and velocity estimation

The estimated linear acceleration is integrated to calculate velocity and position. Zero-velocity updates constrain the estimated velocity when the robot is identified as stationary, reducing—but not eliminating—long-term drift.

**Visual Odometry**

The visual odometry pipeline captures frames from the Raspberry Pi camera using a Jetson-specific GStreamer pipeline.

Motion is estimated using:

Shi–Tomasi corner detection

Pyramidal Lucas–Kanade optical flow

RANSAC-based partial affine transformation estimation

Inlier count and inlier-ratio validation

Pixel-to-metre scale conversion

Exponential smoothing of forward, lateral, and rotational motion

Incremental trajectory integration

Tracked feature points are displayed directly on the camera image. Inliers and rejected tracks are visualised separately, while each estimated motion update is accepted or rejected according to configurable quality thresholds.

**IMU and Visual Fusion**

A lightweight fusion method combines the short-term motion information provided by the IMU with the drift-correcting information obtained from the camera.

The fusion stage combines:

Visual yaw increments with IMU heading

Visual position increments with IMU position changes

Configurable IMU yaw and position weights

World-frame forward and lateral displacement

Cumulative path length and trajectory history

This implementation is intended as an experimental visual-inertial fusion prototype. It does not implement a tightly coupled Extended Kalman Filter in which visual features and inertial states are jointly optimised.

**Real-Time Web Dashboard**

A Flask web server provides live monitoring through a browser.

The interface contains separate visualisations for:

IMU dead-reckoning trajectory

Visual-odometry camera feed and trajectory

Fused IMU and visual trajectory

The application also provides a JSON status endpoint containing the current position, heading, and availability status of each subsystem.

MJPEG streaming is used to deliver the generated frames to the web interface.

**Data Logging and Analysis**

A timestamped results directory is created for every execution. When the program stops, it automatically generates analysis plots including:

IMU dead-reckoning trajectory

Roll, pitch, and yaw over time

Velocity and stationary-state history

IMU drift over time

Sensor calibration-noise summary

Visual-odometry trajectory

IMU and visual trajectory comparison

Drift comparison

Optical-flow tracking quality

IMU, visual, and fused path-length comparison

**Limitations**

The system demonstrates the strengths and weaknesses of both sensing methods:

IMU position estimates accumulate drift because acceleration is integrated twice.

Magnetometer measurements can be affected by motors and nearby metallic objects.

Zero-velocity updates only provide corrections during stationary periods.

Visual odometry requires sufficient texture and lighting.

Fast rotations can cause motion blur and feature loss.

Pixel-to-metre calibration depends on the camera configuration and environment.

The current weighted fusion method is less rigorous than a tightly coupled EKF or optimisation-based VIO system.

**Future Development**

Potential improvements include:

Tightly coupled EKF-based sensor fusion

Camera–IMU timestamp synchronisation

Online accelerometer and gyroscope bias estimation

Camera calibration and distortion correction

Improved monocular scale estimation

Essential-matrix-based 3D motion recovery

ORB-SLAM3, OpenVINS, or VINS-Mono integration

Loop closure

Three-dimensional trajectory estimation

Full visual-inertial SLAM

