import platform
import subprocess
import time

from pathlib import Path

class ClientManager():
    """
    Creates and kills DareFightingICE clients. Houses processes while they run. \
    Verifies that clients are successfully running. Logs client information.

    Args:
        learn: If True, the system is training an agent.
        log_dir: Directory to save client logs.
    """
    def __init__(self, learn, log_dir):
        root_dir = Path(__file__).resolve().parent.parent.parent
        self.client_dir = root_dir / "FightingICE7.1"
        self.os = platform.system()
        self.java = self._find_java(root_dir)
        self.learn = learn
        self.log_dir = log_dir
        self.processes = {}
        self.log_files = {}

    def _find_java(self, root_dir):
        """
        Locates the portable Java runtime installed by the setup script. \
        Falls back to the system's java if the portable runtime is missing.

        Args:
            root_dir: Project root directory containing the .jre folder.

        Returns:
            str: Path to the java executable.
        """
        exe = "java.exe" if self.os == "Windows" else "java"
        portable = root_dir / ".jre" / "bin" / exe
        return str(portable) if portable.exists() else "java"

    def launch_clients(self, ports):
        """
        Launches a client for each port in the ports arg. Verifies \
        that clients successfully launched.

        Args:
            ports: List of ports
        """
        for port in ports:    
            self._create_client(port)

        self._verify_clients(ports)

    def _create_client(self, port):
        """
        Launches a DareFightingICE with the given port argument.

        Args:
            port: Port to connect client to training system.
        """
        join_sym = ""
        if self.os == "Windows":
            join_sym = ";"
        else:
            join_sym = ":"         

        classpath = join_sym.join([
            "FightingICE.jar",
            "./lib/*",
            "./lib/lwjgl/*",
            f"./lib/lwjgl/natives/{self.os.lower()}/amd64/*",
            "./lib/grpc/*",
        ])

        cmd = [
            self.java, "-cp", classpath, "Main",
            "--limithp", "400", "400",
            "--grey-bg",
            "--pyftg-mode",
            "--port", str(port),
        ]

        if self.learn:
            cmd.append("--headless-mode")
            cmd.append("--input-sync")

        log = open(self._log_path(port), "w")
        self.log_files[port] = log
        self.processes[port] = subprocess.Popen(cmd, cwd=self.client_dir, stdout=log, stderr=subprocess.STDOUT)

    def _verify_clients(self, ports):
        """
        Verifies that clients have successfully launched and are waiting \
        for an AI controller to connect.

        Args:
            ports: List of ports used to connect clients to the training system.
        """
        for port in ports:
            log_path = self._log_path(port)
            timeout = time.time() + 10
            while time.time() < timeout:
                polled_val = self.processes[port].poll()
                if polled_val is not None:
                    raise RuntimeError(f"Game client crashed on port {port} with exit code {polled_val}. Check {log_path}")
                if f"listening on {port}" in log_path.read_text(errors="ignore"):
                    break
                time.sleep(0.5)
            else:
                raise TimeoutError(f"Client on {port} never started. Check {log_path}")

    def _log_path(self, port):
        """
        Getter function to return the log path for a client.

        Args:
            port: Port to connect client to training system.

        Returns:
            str: Client log directory.
        """
        return self.log_dir / f"client_{port}.log"

    def close_clients(self):
        """
        Kills open clients stored in the processes class attribute.
        """
        for client in self.processes.values():
            if client.poll() is not None:
                continue

            if self.os == "Windows":
                subprocess.run(["taskkill", "/PID", str(client.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                client.wait()

            else:
                client.terminate()
                try:
                    client.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    client.kill()
                    client.wait()

        for log in self.log_files.values():
            log.close()