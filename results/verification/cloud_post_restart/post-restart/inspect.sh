set -euo pipefail

echo "===== MACHINE ====="
date -u
hostname
tailscale ip -4
uptime
uptime -s

echo "===== OPERATING SYSTEM ====="
grep PRETTY_NAME /etc/os-release
uname -r
dpkg-query -W libc6

echo "===== CPU ====="
lscpu
nproc

echo "===== MEMORY ====="
free -h

echo "===== SOFTWARE ====="
g++ --version | sed -n '1p'
mpirun --version | sed -n '1p'
cmake --version | sed -n '1p'
tailscale version | sed -n '1p'

echo "===== RESTART REQUIREMENT ====="
test ! -f /var/run/reboot-required
echo "No restart required"

echo "===== TAILSCALE SERVICE ====="
systemctl is-active tailscaled

echo "===== CLOUD EXECUTABLES ====="
sha256sum \
    ~/heat-mpi-cloud-builds/baseline-build/heat \
    ~/heat-mpi-cloud-builds/halo-build/heat

if [ "$(hostname)" != "heat-master" ]; then
    echo "===== ORIGINAL EXECUTABLES ====="
    sha256sum \
        ~/heat-mpi/build/heat \
        ~/heat-mpi/build/halo-opt/heat
fi
