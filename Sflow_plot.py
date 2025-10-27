import socket
import struct
import time
from collections import deque, defaultdict
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# ==== 用户可调参数 ====
UDP_PORT = 6343
HISTORY_SEC = 60  # 图上显示最近几秒的窗口

# ==== 状态保存 ====
# 每个 ifIndex 的上一笔绝对计数 + 上一次时间，拿来计算速率
last_state = {}  # ifIndex -> {'t': float, 'ucast': int, 'mcast': int, 'bcast': int}

# 每个 ifIndex 的绘图历史
time_history = defaultdict(lambda: deque(maxlen=HISTORY_SEC))
bcast_history = defaultdict(lambda: deque(maxlen=HISTORY_SEC))

start_time = time.time()

# ==== sFlow 解析 ====

def parse_generic_interface_counters(rec_body):
    """
    把一条 Generic interface counters (enterprise=0, format=1)
    解析出 ifIndex, 以及 out{U/M/B}cast 计数器
    """
    if len(rec_body) < 64:
        return None
    ifIndex    = struct.unpack(">I", rec_body[0:4])[0]
    out_ucast  = struct.unpack(">I", rec_body[52:56])[0]
    out_mcast  = struct.unpack(">I", rec_body[56:60])[0]
    out_bcast  = struct.unpack(">I", rec_body[60:64])[0]
    return ifIndex, out_ucast, out_mcast, out_bcast

def parse_sflow_datagram(data):
    """
    解析整个 sFlow v5 datagram，回传所有接口的 (ifIndex, out_ucast, out_mcast, out_bcast)
    """
    results = []
    if len(data) < 28:
        return results

    version = struct.unpack(">I", data[0:4])[0]
    if version != 5:
        return results

    # sFlow v5 header layout (based on what your switch sends):
    # [0:4]   version
    # [4:8]   agent_type
    # [8:12]  agent_addr (IPv4)
    # [12:16] sub_agent
    # [16:20] seq
    # [20:24] sysUptime
    # [24:28] num_samples
    num_samples = struct.unpack(">I", data[24:28])[0]
    offset = 28

    for _ in range(num_samples):
        if len(data) < offset + 8:
            break

        sample_type, sample_len = struct.unpack(">II", data[offset:offset+8])
        offset += 8

        if len(data) < offset + sample_len:
            break

        sample_blob = data[offset:offset+sample_len]
        offset += sample_len

        # 从你机器抓到的封包可知：
        # cat = sample_type >> 12
        # fmt = sample_type & 0xFFF
        # 你的交换机把 counter-sample 放在 fmt == 2 (即使 cat==0)
        fmt = sample_type & 0xFFF
        if fmt != 2:
            continue  # 我们只吃 counter-sample

        if len(sample_blob) < 12:
            continue

        # counter-sample header
        cs_seq, src_id, rec_cnt = struct.unpack(">III", sample_blob[0:12])
        inner = 12

        for _r in range(rec_cnt):
            if len(sample_blob) < inner + 8:
                break

            rec_type, rec_len = struct.unpack(">II", sample_blob[inner:inner+8])
            inner += 8

            if len(sample_blob) < inner + rec_len:
                break

            rec_body = sample_blob[inner:inner+rec_len]
            inner += rec_len

            ent = rec_type >> 12
            frm = rec_type & 0xFFF

            # 我们只关心 enterprise=0, format=1 (Generic interface counters)
            if ent == 0 and frm == 1:
                parsed = parse_generic_interface_counters(rec_body)
                if parsed:
                    results.append(parsed)

    return results

# ==== Socket ====

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", UDP_PORT))
sock.setblocking(False)

print(f"Listening on UDP {UDP_PORT} for per-port sFlow counters...")
print("Plotting per-port Broadcast pkts/s, ignoring zero-rate points.\n")

# ==== Matplotlib 初始化 ====

fig, ax = plt.subplots()
ax.set_xlabel("Time (s)")
ax.set_ylabel("Broadcast pkts/s")
ax.set_title("Real-time Broadcast Rate per Port (sFlow; zero-rate points skipped)")

lines_by_ifindex = {}      # ifIndex -> Line2D
assigned_color = {}        # ifIndex -> color string
palette = [
    "tab:blue", "tab:orange", "tab:green", "tab:red",
    "tab:purple", "tab:brown", "tab:pink", "tab:gray",
    "tab:olive", "tab:cyan"
]

def get_line_for_ifindex(ifindex):
    """给新的 ifIndex 建一条线（或取回已存在的线）"""
    if ifindex in lines_by_ifindex:
        return lines_by_ifindex[ifindex]

    # 分配颜色
    if ifindex not in assigned_color:
        c = palette[len(assigned_color) % len(palette)]
        assigned_color[ifindex] = c

    # label 用 ifIndex，等你确认谁是Port5/Port6再换成Port名称
    line_obj, = ax.plot([], [], label=f"ifIndex={ifindex}",
                        color=assigned_color[ifindex])
    lines_by_ifindex[ifindex] = line_obj

    ax.legend(loc="upper right")
    return line_obj

# ==== 动画更新函数 ====

def update_plot(_frame_number):
    """
    这个函数每秒被 Matplotlib 动画调用一次:
    - 把 socket 里目前所有 sFlow 包都吃掉
    - 计算各 ifIndex 的速率
    - 对于 Broadcast rate > 0 的点，append 到历史
    - 重新画图
    """
    global last_state

    # 1. 从 socket 取尽所有目前等着的 sFlow 封包
    while True:
        try:
            data, addr = sock.recvfrom(65535)
        except BlockingIOError:
            break  # 没有更多了

        now = time.time()
        counters = parse_sflow_datagram(data)
        if not counters:
            continue

        for (ifindex, u_now, m_now, b_now) in counters:
            # 如果我们有上一笔，就计算差分速率
            if ifindex in last_state:
                prev = last_state[ifindex]
                dt = now - prev['t']
                if dt <= 0:
                    dt = 1.0
                u_rate = (u_now - prev['ucast']) / dt
                m_rate = (m_now - prev['mcast']) / dt
                b_rate = (b_now - prev['bcast']) / dt
            else:
                u_rate = m_rate = b_rate = 0.0

            # 更新 last_state，确保下一秒可算差分
            last_state[ifindex] = {
                't': now,
                'ucast': u_now,
                'mcast': m_now,
                'bcast': b_now
            }

            # 把这次的速率打印出来（你想看现在状态）
            print(
                f"[{time.strftime('%H:%M:%S')}] "
                f"ifIndex={ifindex} "
                f"Uni={u_rate:.2f} pkts/s, "
                f"Mul={m_rate:.2f} pkts/s, "
                f"Broad={b_rate:.2f} pkts/s"
            )

            # 关键逻辑：只有当 b_rate > 0 才把点写进图的历史
            if b_rate > 0:
                rel_t = now - start_time
                time_history[ifindex].append(rel_t)
                bcast_history[ifindex].append(b_rate)

    # 2. 更新每条线
    ymax = 1.0
    for ifindex, line in list(lines_by_ifindex.items()):
        xs = list(time_history[ifindex])
        ys = list(bcast_history[ifindex])

        line.set_data(xs, ys)

        # 更新动态坐标轴范围
        if xs:
            xmax = xs[-1]
            ax.set_xlim(max(0, xmax - HISTORY_SEC), xmax + 1)

        if ys:
            local_max = max(ys)
            if local_max > ymax:
                ymax = local_max

    ax.set_ylim(0, ymax * 1.2)

    # 确保每个 ifIndex 都有线（新接口会在这里被建线）
    for ifindex in time_history.keys():
        get_line_for_ifindex(ifindex)

    # 返回要重绘的物件
    return list(lines_by_ifindex.values())

# 3. 启动动画
ani = animation.FuncAnimation(fig, update_plot, interval=1000)

# 4. 进入图的事件循环（注意：不要 Ctrl+C 打断它，关图窗它才会退出）
plt.show()
