import matplotlib.pyplot as plt

def plot_series(t, y1, title, label):
    fig = plt.figure()
    plt.plot(t, y1, label=label)
    plt.xlabel("Time")
    plt.ylabel("y1 (Posisi)")
    plt.title(title)
    plt.legend()
    return fig

def plot_compare(sol_a, name_a, sol_b, name_b, title):
    fig = plt.figure()
    plt.plot(sol_a.t, sol_a.y[0], label=name_a)
    plt.plot(sol_b.t, sol_b.y[0], label=name_b)
    plt.xlabel("Time")
    plt.ylabel("y1 (Posisi)")
    plt.title(title)
    plt.legend()
    return fig

def plot_phase(sol, title):
    fig = plt.figure()
    plt.plot(sol.y[0], sol.y[1])
    plt.xlabel("y1 (Posisi)")
    plt.ylabel("y2 (Kecepatan)")
    plt.title(title)
    return fig
