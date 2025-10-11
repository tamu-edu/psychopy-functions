# We were not able to use the psychopy-tobii package, so we
# implement our own Tobii eye tracker support here based on the Tobii SDK.

import serial
import tobii_research as tr
import h5py
import threading
import time
from datetime import datetime
import math

class TobiiRecorder:
    def __init__(self, eyetracker, filename=None):
        self.eyetracker = eyetracker
        self.filename = filename or f"eyetracking_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.h5"
        self.recording = False
        self.data_lock = threading.Lock()
        
        # Data buffers
        self.gaze_data_buffer = []
        
        # Initialize HDF5 file
        self.init_hdf5_file()
        
        self.recording_start_unix_time = None
        self.recording_start_device_time = None
    def check_available_frequencies(self):
        """Check what sampling frequencies are supported by this eye tracker"""
        try:
            available_freqs = self.eyetracker.get_all_gaze_output_frequencies()
            current_freq = self.eyetracker.get_gaze_output_frequency()
            
            print(f"Current sampling frequency: {current_freq} Hz")
            print(f"Available frequencies: {available_freqs} Hz")
            return available_freqs
        except Exception as e:
            print(f"Error checking frequencies: {e}")
            return None

    def set_sampling_frequency(self, desired_freq):
        """Set the eye tracker sampling frequency"""
        try:
            # Check if the desired frequency is available
            available_freqs = self.eyetracker.get_all_gaze_output_frequencies()
            
            if desired_freq not in available_freqs:
                print(f"Warning: {desired_freq} Hz not available.")
                print(f"Available frequencies: {available_freqs}")
                return False
            
            # Set the frequency
            self.eyetracker.set_gaze_output_frequency(desired_freq)
            
            # Verify it was set
            actual_freq = self.eyetracker.get_gaze_output_frequency()
            print(f"Sampling frequency set to: {actual_freq} Hz")
            
            return actual_freq == desired_freq
            
        except Exception as e:
            print(f"Error setting sampling frequency: {e}")
            return False
    
    def update_timing_sync(self, first_gaze_data):
        """Update timing synchronization info with first gaze sample"""
        try:
            with h5py.File(self.filename, 'a') as f:
                timing_group = f['timing_sync']
                timing_group.attrs['unix_start_time_us'] = self.recording_start_unix_time
                timing_group.attrs['device_start_time_us'] = first_gaze_data.device_time_stamp
                timing_group.attrs['system_start_time_us'] = first_gaze_data.system_time_stamp
                timing_group.attrs['sync_established'] = True
                
            print(f"Timing sync established:")
            print(f"  Unix start: {self.recording_start_unix_time}")
            print(f"  Device start: {first_gaze_data.device_time_stamp}")
            print(f"  System start: {first_gaze_data.system_time_stamp}")
            
        except Exception as e:
            print(f"Error updating timing sync: {e}")
            
    def init_hdf5_file(self):
        """Initialize HDF5 file with datasets"""
        with h5py.File(self.filename, 'w') as f:
            # Gaze data dataset
            gaze_dt = np.dtype([
                ('device_time_stamp', 'i8'),
                ('system_time_stamp', 'i8'),
                # ... rest of your existing gaze data fields ...
                ('left_gaze_point_on_display_area_x', 'f4'),
                ('left_gaze_point_on_display_area_y', 'f4'),
                ('left_gaze_point_in_user_coordinate_system_x', 'f4'),
                ('left_gaze_point_in_user_coordinate_system_y', 'f4'),
                ('left_gaze_point_in_user_coordinate_system_z', 'f4'),
                ('left_gaze_point_validity', 'i1'),
                ('right_gaze_point_on_display_area_x', 'f4'),
                ('right_gaze_point_on_display_area_y', 'f4'),
                ('right_gaze_point_in_user_coordinate_system_x', 'f4'),
                ('right_gaze_point_in_user_coordinate_system_y', 'f4'),
                ('right_gaze_point_in_user_coordinate_system_z', 'f4'),
                ('right_gaze_point_validity', 'i1'),
                ('left_pupil_diameter', 'f4'),
                ('left_pupil_validity', 'i1'),
                ('right_pupil_diameter', 'f4'),
                ('right_pupil_validity', 'i1')
            ])
            f.create_dataset('gaze_data', (0,), maxshape=(None,), dtype=gaze_dt)
            
            # Store eyetracker info
            info_group = f.create_group('eyetracker_info')
            info_group.attrs['model'] = self.eyetracker.model
            info_group.attrs['serial_number'] = self.eyetracker.serial_number
            info_group.attrs['firmware_version'] = self.eyetracker.firmware_version
            info_group.attrs['sampling_frequency'] = self.eyetracker.get_gaze_output_frequency()
            
            # CREATE TIMING SYNCHRONIZATION INFO HERE
            timing_group = f.create_group('timing_sync')
            # Initialize with placeholder values - will be updated when recording starts
            timing_group.attrs['unix_start_time_us'] = 0  # Unix time in microseconds when recording started
            timing_group.attrs['device_start_time_us'] = 0  # Device time of first gaze sample
            timing_group.attrs['system_start_time_us'] = 0  # System time of first gaze sample
            timing_group.attrs['sync_established'] = False  # Flag indicating if sync was established
            timing_group.attrs['notes'] = 'Timing synchronization between Unix time (events) and device/system time (gaze)'
            
    def gaze_data_callback(self, gaze_data):
        """Callback function for gaze data"""
        if not self.recording:
            return
        
        with self.data_lock:
            try:
                # Update timing sync with first sample (only runs once)
                if not hasattr(self, 'sync_updated') or not self.sync_updated:
                    self.update_timing_sync(gaze_data)
                    self.sync_updated = True
                
                # Extract relevant data using attributes (runs for EVERY sample)
                data_point = (
                    gaze_data.device_time_stamp,
                    gaze_data.system_time_stamp,
                    gaze_data.left_eye.gaze_point.position_on_display_area[0] if gaze_data.left_eye.gaze_point.validity else np.nan,
                    gaze_data.left_eye.gaze_point.position_on_display_area[1] if gaze_data.left_eye.gaze_point.validity else np.nan,
                    gaze_data.left_eye.gaze_point.position_in_user_coordinates[0] if gaze_data.left_eye.gaze_point.validity else np.nan,
                    gaze_data.left_eye.gaze_point.position_in_user_coordinates[1] if gaze_data.left_eye.gaze_point.validity else np.nan,
                    gaze_data.left_eye.gaze_point.position_in_user_coordinates[2] if gaze_data.left_eye.gaze_point.validity else np.nan,
                    1 if gaze_data.left_eye.gaze_point.validity else 0,
                    gaze_data.right_eye.gaze_point.position_on_display_area[0] if gaze_data.right_eye.gaze_point.validity else np.nan,
                    gaze_data.right_eye.gaze_point.position_on_display_area[1] if gaze_data.right_eye.gaze_point.validity else np.nan,
                    gaze_data.right_eye.gaze_point.position_in_user_coordinates[0] if gaze_data.right_eye.gaze_point.validity else np.nan,
                    gaze_data.right_eye.gaze_point.position_in_user_coordinates[1] if gaze_data.right_eye.gaze_point.validity else np.nan,
                    gaze_data.right_eye.gaze_point.position_in_user_coordinates[2] if gaze_data.right_eye.gaze_point.validity else np.nan,
                    1 if gaze_data.right_eye.gaze_point.validity else 0,
                    gaze_data.left_eye.pupil.diameter if gaze_data.left_eye.pupil.validity else np.nan,
                    1 if gaze_data.left_eye.pupil.validity else 0,
                    gaze_data.right_eye.pupil.diameter if gaze_data.right_eye.pupil.validity else np.nan,
                    1 if gaze_data.right_eye.pupil.validity else 0
                )
                
                self.gaze_data_buffer.append(data_point)
                
                # Write to file every 100 samples to avoid too frequent I/O
                if len(self.gaze_data_buffer) >= 100:
                    self.flush_data()
                    
            except Exception as e:
                print(f"Error in gaze_data_callback: {e}")
                # Skip this sample
                pass
                
    def flush_data(self):
        """Write buffered data to HDF5 file"""
        if not self.gaze_data_buffer:
            return
            
        with h5py.File(self.filename, 'a') as f:
            dataset = f['gaze_data']
            
            # Resize dataset
            old_size = dataset.shape[0]
            new_size = old_size + len(self.gaze_data_buffer)
            dataset.resize((new_size,))
            
            # Add new data
            dataset[old_size:new_size] = self.gaze_data_buffer
            
        # Clear buffer
        self.gaze_data_buffer.clear()
    
    def start_recording(self):
        """Start recording eyetracking data"""
        if self.recording:
            print("Already recording!")
            return
        
        print("Starting eyetracking recording...")
        
        # Record synchronization timestamps
        self.recording_start_unix_time = time.time() * 1e6  # Unix microseconds
        
        self.recording = True
        self.eyetracker.subscribe_to(tr.EYETRACKER_GAZE_DATA, self.gaze_data_callback)
        
        # Wait for first gaze sample to get device time
        time.sleep(0.1)  # Small delay to ensure we get first sample
        
        print(f"Recording to: {self.filename}")
        print(f"Recording started at Unix time: {self.recording_start_unix_time}")
    
    def pause_recording(self):
        """Pause recording (stops data collection but keeps file open)"""
        if not self.recording:
            print("Not currently recording!")
            return
            
        print("Pausing eyetracking recording...")
        self.recording = False
        
        # Flush any remaining data
        with self.data_lock:
            self.flush_data()
    
    def resume_recording(self):
        """Resume recording to the same file"""
        if self.recording:
            print("Already recording!")
            return
            
        print("Resuming eyetracking recording...")
        self.recording = True
    
    def stop_recording(self):
        """Stop recording and close file"""
        if not self.recording:
            print("Not currently recording!")
            return
            
        print("Stopping eyetracking recording...")
        self.recording = False
        
        # Unsubscribe from gaze data
        self.eyetracker.unsubscribe_from(tr.EYETRACKER_GAZE_DATA, self.gaze_data_callback)
        
        # Flush any remaining data
        with self.data_lock:
            self.flush_data()
            
        print(f"Recording saved to: {self.filename}")
    
    def add_event_marker(self, event_name, timestamp=None):
        """Add an event marker to the data file"""
        if timestamp is None:
            # Use the same time.time() call as in start_recording for consistency
            timestamp = time.time() * 1000000  # Convert to microseconds
    
        # Make sure this timestamp is close to recording_start_unix_time for validation
        if hasattr(self, 'recording_start_unix_time'):
            time_since_start = timestamp - self.recording_start_unix_time
            if time_since_start < 0:
                print(f"Warning: Event timestamp ({timestamp}) is before recording start ({self.recording_start_unix_time})")
            
        with h5py.File(self.filename, 'a') as f:
            if 'events' not in f:
                # Create events dataset if it doesn't exist
                event_dt = np.dtype([
                    ('timestamp', 'i8'),
                    ('event_name', 'S100')
                ])
                f.create_dataset('events', (0,), maxshape=(None,), dtype=event_dt)
            
            events_dataset = f['events']
            old_size = events_dataset.shape[0]
            events_dataset.resize((old_size + 1,))
            events_dataset[old_size] = (timestamp, event_name.encode('utf-8'))
            
class TobiiCalibration:
    def __init__(self, win, eyetracker, screen_width=None, screen_height=None):
        self.win = win
        self.eyetracker = eyetracker
        self.calibration = tr.ScreenBasedCalibration(eyetracker)
        
        # Store screen dimensions
        self.screen_width = screen_width or 1920
        self.screen_height = screen_height or 1200
        
        # Create visual stimuli
        self.calibration_dot = visual.Circle(
            win=self.win,
            radius=0.01,
            fillColor='red',
            lineColor='red'
        )
        
        bottom_position = -0.3  # 80% down from center = -0.4
        
        self.instruction_text = visual.TextStim(
            win=self.win,
            text="Look at the red dot and press SPACE when ready",
            pos=(0, bottom_position),
            height=0.04,
            wrapWidth=1.2  # Allow text wrapping if needed
        )
    
    def run_calibration(self):
        """Run full calibration procedure"""
        # Calibration points (normalized coordinates)
        points = [
            (0.1, 0.1), (0.9, 0.1), (0.5, 0.5), (0.1, 0.9), (0.9, 0.9)
        ]
        shuffle(points)
        print("Starting calibration...")
        self.calibration.enter_calibration_mode()
        
        try:
            for point in points:
                self.collect_point(point)
            
            # Compute calibration
            result = self.calibration.compute_and_apply()
            
            if result.status == tr.CALIBRATION_STATUS_SUCCESS:
                print("Calibration successful!")
                return True
            else:
                print(f"Calibration failed: {result.status}")
                return False
                
        finally:
            self.calibration.leave_calibration_mode()
    
    def collect_point(self, point):
        """Collect data for a single calibration point"""
        # Calculate aspect ratio
        aspect_ratio = self.screen_width / self.screen_height  # 1920/1200 = 1.6
        
        # Convert Tobii normalized coordinates (0-1) to PsychoPy height units
        # Horizontal: 0-1 -> -aspect_ratio/2 to +aspect_ratio/2
        win_x = (point[0] - 0.5) * aspect_ratio  # -0.8 to +0.8
        # Vertical: 0-1 -> +0.5 to -0.5 (note: Y is flipped)
        win_y = (0.5 - point[1])  # +0.5 to -0.5
        
        print(f"Tobii point {point} -> PsychoPy ({win_x:.2f}, {win_y:.2f})")
        
        # Show calibration point
        self.calibration_dot.pos = (win_x, win_y)
        self.calibration_dot.draw()
        self.instruction_text.draw()
        self.win.flip()
        
        # Wait for participant to look at point
        core.wait(1.0)
        
        # Collect calibration data (still use original Tobii coordinates)
        self.calibration.collect_data(point[0], point[1])
        
        # Wait for keypress to continue
        event.waitKeys(keyList=['space'])
        
        # Clear screen
        self.win.flip()
        core.wait(0.5)
        
class TobiiValidation:
    def __init__(self, win, eyetracker, screen_width=None, screen_height=None):
        self.win = win
        self.eyetracker = eyetracker
        self.gaze_data = []
        
        # Store screen dimensions  
        self.screen_width = screen_width or 1920
        self.screen_height = screen_height or 1200
        
        # Visual elements
        self.validation_dot = visual.Circle(
            win=self.win,
            radius=0.01,
            fillColor='blue',
            lineColor='blue'
        )
        
        # Position text at bottom of screen
        bottom_position = -0.3
        
        self.instruction_text = visual.TextStim(
            win=self.win,
            text="Look at the blue dot. Press SPACE when ready.",
            pos=(0, bottom_position),
            height=0.04,
            color='white',
            wrapWidth=1.2
        )
        
        self.results_text = visual.TextStim(
            win=self.win,
            text="",
            pos=(0, 0),
            height=0.035,
            color='white',
            wrapWidth=1.4  # Allow wider text for results
        )
    
    def gaze_data_callback(self, gaze_data_sample):
        """Callback function to collect gaze data"""
        self.gaze_data.append(gaze_data_sample)
    
    def run_validation(self, validation_points=None, duration_per_point=2.0):
        """
        Run validation procedure
        
        Args:
            validation_points: List of (x, y) coordinates in normalized space (0-1)
            duration_per_point: How long to collect data per point (seconds)
        """
        if validation_points is None:
            # Default 9-point validation
            validation_points = [
                (0.1, 0.1), (0.5, 0.1), (0.9, 0.1),  # Top row
                (0.1, 0.5), (0.5, 0.5), (0.9, 0.5),  # Middle row
                (0.1, 0.9), (0.5, 0.9), (0.9, 0.9)   # Bottom row
            ]
            shuffle(validation_points)
        
        print("Starting validation...")
        
        # Subscribe to gaze data
        self.eyetracker.subscribe_to(tr.EYETRACKER_GAZE_DATA, self.gaze_data_callback)
        
        validation_results = []
        
        try:
            for i, point in enumerate(validation_points):
                print(f"Validating point {i+1}/{len(validation_points)}: {point}")
                
                # Collect data for this point
                point_result = self.validate_single_point(point, duration_per_point)
                validation_results.append(point_result)
                
                # Short break between points
                core.wait(0.5)
            
            # Calculate overall validation metrics
            overall_results = self.calculate_validation_metrics(validation_results)
            
            # Display results
            self.display_results(overall_results, validation_results)
            
            return overall_results
            
        finally:
            # Unsubscribe from gaze data
            self.eyetracker.unsubscribe_from(tr.EYETRACKER_GAZE_DATA, self.gaze_data_callback)
    
    def validate_single_point(self, target_point, duration):
        """Validate a single point and return accuracy metrics"""
        
        # Calculate aspect ratio
        aspect_ratio = self.screen_width / self.screen_height
        
        # Convert to PsychoPy height coordinates
        win_x = (target_point[0] - 0.5) * aspect_ratio
        win_y = (0.5 - target_point[1])
        
        print(f"Validating Tobii point {target_point} -> PsychoPy ({win_x:.2f}, {win_y:.2f})")
        
        # Show instructions
        self.validation_dot.pos = (win_x, win_y)
        self.validation_dot.draw()
        self.instruction_text.draw()
        self.win.flip()
        
        # Wait for participant readiness
        event.waitKeys(keyList=['space'])
        
        # Clear gaze data buffer
        self.gaze_data.clear()
        
        # Show validation point and collect data
        self.validation_dot.draw()
        self.win.flip()
        
        # Collect data for specified duration
        core.wait(duration)
        
        # Clear screen
        self.win.flip()
        
        # Process collected gaze data
        return self.process_gaze_data(target_point, self.gaze_data.copy())
        
    def process_gaze_data(self, target_point, gaze_samples):
        """Process gaze data and calculate accuracy metrics for a point"""
        
        if not gaze_samples:
            print("No gaze samples collected!")
            return self._create_empty_result(target_point)
        
        print(f"Processing {len(gaze_samples)} gaze samples for point {target_point}")
        
        valid_samples = []
        
        # Process each sample
        for sample in gaze_samples:
            try:
                # Access as attributes (not dictionary keys!)
                left_eye = sample.left_eye
                right_eye = sample.right_eye
                
                # Check validity and get gaze positions
                left_valid = False
                right_valid = False
                left_gaze = None
                right_gaze = None
                
                # Check left eye
                if hasattr(left_eye, 'gaze_point') and hasattr(left_eye.gaze_point, 'validity'):
                    left_valid = left_eye.gaze_point.validity
                    if left_valid and hasattr(left_eye.gaze_point, 'position_on_display_area'):
                        left_gaze = left_eye.gaze_point.position_on_display_area
                
                # Check right eye
                if hasattr(right_eye, 'gaze_point') and hasattr(right_eye.gaze_point, 'validity'):
                    right_valid = right_eye.gaze_point.validity
                    if right_valid and hasattr(right_eye.gaze_point, 'position_on_display_area'):
                        right_gaze = right_eye.gaze_point.position_on_display_area
                
                # Use valid gaze data
                if left_valid and right_valid:
                    # Average both eyes
                    gaze_x = (left_gaze[0] + right_gaze[0]) / 2
                    gaze_y = (left_gaze[1] + right_gaze[1]) / 2
                    valid_samples.append((gaze_x, gaze_y))
                elif left_valid:
                    # Use left eye only
                    gaze_x = left_gaze[0]
                    gaze_y = left_gaze[1]
                    valid_samples.append((gaze_x, gaze_y))
                elif right_valid:
                    # Use right eye only
                    gaze_x = right_gaze[0]
                    gaze_y = right_gaze[1]
                    valid_samples.append((gaze_x, gaze_y))
                            
            except Exception as e:
                # Skip invalid samples
                continue
        
        print(f"Found {len(valid_samples)} valid samples out of {len(gaze_samples)} total")
        
        if not valid_samples:
            return self._create_empty_result(target_point)
        
        # Calculate metrics
        valid_samples = np.array(valid_samples)
        mean_gaze = np.mean(valid_samples, axis=0)
        
        # Calculate accuracy (distance from target to mean gaze)
        accuracy = self.calculate_distance(target_point, mean_gaze)
        accuracy_degrees = self.pixels_to_degrees(accuracy)
        
        # Calculate precision (standard deviation of gaze points)
        distances = [self.calculate_distance(mean_gaze, sample) for sample in valid_samples]
        precision = np.std(distances) if distances else 0
        precision_degrees = self.pixels_to_degrees(precision)
        
        # Data loss percentage
        data_loss = (1 - len(valid_samples) / len(gaze_samples)) * 100
        
        result = {
            'target': target_point,
            'mean_gaze': mean_gaze,
            'mean_error': accuracy,
            'std_error': precision,
            'accuracy_degrees': accuracy_degrees,
            'precision_degrees': precision_degrees,
            'data_loss': data_loss,
            'sample_count': len(valid_samples)
        }
        
        print(f"Point {target_point}: Accuracy = {accuracy_degrees:.2f}°, Precision = {precision_degrees:.2f}°, Data loss = {data_loss:.1f}%")
        
        return result
    
    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def pixels_to_degrees(self, pixel_distance, screen_width_cm=50, 
                         screen_distance_cm=65, screen_width_pixels=1920):
        """
        Convert pixel distance to degrees of visual angle
        
        Args:
            pixel_distance: Distance in normalized coordinates (0-1)
            screen_width_cm: Physical width of screen in cm
            screen_distance_cm: Distance from eye to screen in cm
            screen_width_pixels: Screen width in pixels
        """
        # Convert normalized distance to cm
        distance_cm = pixel_distance * screen_width_cm
        
        # Calculate visual angle in degrees
        visual_angle = math.degrees(math.atan(distance_cm / screen_distance_cm))
        
        return visual_angle
    
    def calculate_validation_metrics(self, point_results):
        """Calculate overall validation metrics"""
        
        valid_points = [r for r in point_results if r['sample_count'] > 0]
        
        if not valid_points:
            return {
                'mean_accuracy_degrees': float('inf'),
                'mean_precision_degrees': float('inf'),
                'mean_data_loss': 100.0,
                'points_validated': 0
            }
        
        accuracies = [r['accuracy_degrees'] for r in valid_points]
        precisions = [r['precision_degrees'] for r in valid_points]
        data_losses = [r['data_loss'] for r in valid_points]
        
        return {
            'mean_accuracy_degrees': np.mean(accuracies),
            'mean_precision_degrees': np.mean(precisions),
            'max_accuracy_degrees': np.max(accuracies),
            'mean_data_loss': np.mean(data_losses),
            'points_validated': len(valid_points),
            'total_points': len(point_results)
        }
    
    def display_results(self, overall_results, point_results):
        """Display validation results on screen"""
        
        results_text = f"""
VALIDATION RESULTS

Overall Metrics:
Mean Accuracy: {overall_results['mean_accuracy_degrees']:.2f}°
Mean Precision: {overall_results['mean_precision_degrees']:.2f}°
Max Error: {overall_results['max_accuracy_degrees']:.2f}°
Data Loss: {overall_results['mean_data_loss']:.1f}%
Points Validated: {overall_results['points_validated']}/{overall_results['total_points']}

Quality Assessment:
"""
        
        # Add quality assessment
        if overall_results['mean_accuracy_degrees'] < 1.0:
            results_text += "Excellent calibration quality"
        elif overall_results['mean_accuracy_degrees'] < 2.0:
            results_text += "Good calibration quality"
        elif overall_results['mean_accuracy_degrees'] < 3.0:
            results_text += "Acceptable calibration quality"
        else:
            results_text += "Poor calibration - consider recalibrating"
        
        results_text += "\n\nPress SPACE to continue or 'r' to recalibrate"
        
        self.results_text.text = results_text
        self.results_text.draw()
        self.win.flip()
        
        # Wait for response
        keys = event.waitKeys(keyList=['space', 'r'])
        
        return 'r' in keys  # Return True if recalibration requested
