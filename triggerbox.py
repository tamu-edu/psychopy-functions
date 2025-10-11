class TriggerBox:
    def __init__(self, port_name='COM3', baudrate=9600):
        """Initialize the trigger box connection with enhanced error handling"""
        self.port_name = port_name
        self.baudrate = baudrate
        self.port = None
        self._connect()
        
    def _connect(self):
        """Establish connection to the trigger box with detailed error handling"""
        try:
            self.port = serial.Serial(
                port=self.port_name,
                baudrate=self.baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=0,
                xonxoff=False,
                rtscts=False,
                dsrdtr=False
            )
            
            if not self.port.is_open:
                raise RuntimeError("Failed to open serial port")
                
            # Clear the port and initialize to zero
            self.port.flush()
            self.port.reset_input_buffer()
            self.port.reset_output_buffer()
            self.send_trigger(0)
            
            logging.info(f"Trigger box successfully connected on {self.port_name}")
            
        except serial.SerialException as e:
            error_msg = f"Serial port error on {self.port_name}: {str(e)}"
            logging.error(error_msg)
            raise RuntimeError(error_msg)
        except Exception as e:
            error_msg = f"Unexpected error connecting to trigger box: {str(e)}"
            logging.error(error_msg)
            raise RuntimeError(error_msg)
    
    def send_trigger(self, value):
        """Send a trigger value and automatically reset with error handling"""
        if not isinstance(value, int) or value < 0 or value > 255:
            raise ValueError("Trigger value must be an integer between 0 and 255")
            
        if self.port is None or not self.port.is_open:
            raise RuntimeError("Trigger box not connected or port closed")
            
        try:
            # Send trigger value
            self.port.write(bytes([value]))
            self.port.flush()
            core.wait(0.01)  # 10ms pulse width
            
            # Reset to zero
            self.port.write(bytes([0]))
            self.port.flush()
            core.wait(0.002)  # 2ms minimum gap between triggers
            
        except serial.SerialException as e:
            error_msg = f"Serial communication error sending trigger {value}: {str(e)}"
            logging.error(error_msg)
            raise RuntimeError(error_msg)
        except Exception as e:
            error_msg = f"Unexpected error sending trigger {value}: {str(e)}"
            logging.error(error_msg)
            raise RuntimeError(error_msg)
    
    def close(self):
        """Safely close the serial port connection"""
        try:
            if self.port is not None and self.port.is_open:
                self.send_trigger(0)  # Reset to zero before closing
                self.port.flush()
                self.port.close()
                logging.info("Trigger box connection closed successfully")
        except Exception as e:
            logging.warning(f"Error closing trigger box connection: {str(e)}")
        finally:
            self.port = None
            
    def __enter__(self):
        """Context manager entry"""
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()