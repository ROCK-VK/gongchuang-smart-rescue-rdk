# -*- coding: utf-8 -*-
import os
import sys
import paramiko

RDK_IP = os.environ.get('RDK_IP', '192.168.1.100')
RDK_USER = os.environ.get('RDK_USER', 'root')
RDK_PASS = os.environ.get('RDK_PASS', '')

def get_ssh_client():
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(RDK_IP, port=22, username=RDK_USER, password=RDK_PASS, timeout=10)
    return ssh

def run_cmd(cmd: str):
    ssh = get_ssh_client()
    try:
        stdin, stdout, stderr = ssh.exec_command(cmd)
        out = stdout.read().decode('utf-8', errors='replace').strip()
        err = stderr.read().decode('utf-8', errors='replace').strip()
        code = stdout.channel.recv_exit_status()
        return code, out, err
    finally:
        ssh.close()

def upload_file(local_path: str, remote_path: str):
    ssh = get_ssh_client()
    try:
        sftp = ssh.open_sftp()
        # 确保目标目录存在
        remote_dir = os.path.dirname(remote_path).replace('\\', '/')
        try:
            sftp.stat(remote_dir)
        except IOError:
            run_cmd(f"mkdir -p '{remote_dir}'")
            
        print(f"Uploading {local_path} -> {remote_path}...")
        sftp.put(local_path, remote_path)
        print(f"Uploaded successfully: {remote_path}")
        sftp.close()
    finally:
        ssh.close()

def upload_dir(local_dir: str, remote_dir: str, exclude_exts=('.pyc', '.git', '.tmp')):
    ssh = get_ssh_client()
    try:
        sftp = ssh.open_sftp()
        run_cmd(f"mkdir -p '{remote_dir}'")
        for root, dirs, files in os.walk(local_dir):
            if '__pycache__' in root or '.venv' in root:
                continue
            rel_dir = os.path.relpath(root, local_dir).replace('\\', '/')
            cur_remote_dir = (remote_dir + '/' + rel_dir).rstrip('/.')
            try:
                sftp.stat(cur_remote_dir)
            except IOError:
                run_cmd(f"mkdir -p '{cur_remote_dir}'")
                
            for f in files:
                if any(f.endswith(ext) for ext in exclude_exts):
                    continue
                local_file = os.path.join(root, f)
                remote_file = f"{cur_remote_dir}/{f}"
                print(f"Uploading {f} -> {remote_file}")
                sftp.put(local_file, remote_file)
        sftp.close()
        print(f"Directory {local_dir} uploaded to {remote_dir} completely!")
    finally:
        ssh.close()

if __name__ == '__main__':
    code, out, err = run_cmd("python3 -c 'import serial; print(serial.__file__)'")
    print("Code:", code)
    print("Python3 serial:", out)
    code, out, err = run_cmd("/userdata/rdk_uart5_gateway/venv/bin/python -c 'import serial; print(serial.__file__)'")
    print("Venv serial:", out)
