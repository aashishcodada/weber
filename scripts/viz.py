import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, MovieWriter
from scipy.stats import binned_statistic_2d
from sklearn import metrics
from tqdm import tqdm


# region MODEL PERFORMANCE
def loss_curve(tlc, vlc, ac=None, title=''):
    plt.plot(tlc, label='train')
    plt.plot(vlc, label='val')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.legend()
    plt.title(title)
    if ac is not None:
        plt.twinx()
        plt.plot(ac, label='accuracy', color='green', linestyle='--')
        plt.ylabel('accuracy')
        plt.legend(loc='center right')
    plt.show()
    return plt.gcf()

def clf_report_model(pred, labels, categories=('W', 'N1', 'N2', 'N3', 'REM')):
    pred_labels = pred.argmax(axis=-1)
    mask = labels != -1

    confmat = metrics.confusion_matrix(labels[mask], pred_labels[mask], normalize='true')
    disp = metrics.ConfusionMatrixDisplay(confmat, display_labels=categories)
    disp.plot(cmap='Blues', values_format='.2f', colorbar=False)
    disp.ax_.grid(False)
    disp.figure_.set_size_inches(3, 3)
    disp.ax_.set_title(f'overall accuracy: {metrics.accuracy_score(labels[mask], pred_labels[mask]):.4f}')

    report = metrics.classification_report(labels[mask], pred_labels[mask], target_names=categories)
    print(report)

    return report

# region VISUALIZATIONS
# define a colormap for sleep stages: W, N1, N2, N3, R
CM = mpl.colors.ListedColormap(["#790eff", "#ff00a2", "#001AFF", "#000000", "#6affff"])

def plot_hypnogram(l_all:torch.Tensor|np.ndarray, CM=CM, x_data=None):
    """
    plot hypnogram as colored background spans, with different colors for each sleep stage
    :type l_all: torch.Tensor
    :param l_all: tensor of shape (n_samples,) containing sleep stage labels for each time
    point, with values in {0, 1, 2, 3, 4} representing different sleep stages
    """
    if x_data is None:
        x_data = np.arange(len(l_all))
    assert l_all.shape[0] == x_data.shape[0], "l_all and x_data must have the same length"

    if isinstance(l_all, np.ndarray):
        l_all = torch.from_numpy(l_all)
    assert isinstance(l_all, torch.Tensor), "l_all must be a torch.Tensor or a numpy.ndarray"

    transitions = (l_all[1:] != l_all[:-1]).nonzero().T[0]+1
    edges = np.c_[np.r_[0, transitions], np.r_[transitions, len(x_data)-1]]
    ax = plt.gca()
    for i in edges:
        ax.axvspan(*x_data[i], color=CM.colors[l_all[i[0]]], alpha=1)
    ax.set_xlim(0, max(x_data))

def scatter_umap(y_red, l_all, CM=CM, auto_cbar=True):
    """
    scatter plot of UMAP-reduced data colored by sleep stage labels

    :type y_red: np.ndarray
    :param y_red: array of shape (n_samples, 2) representing UMAP-reduced data points
    :type l_all: np.ndarray
    :param l_all: array of shape (n_samples,) containing sleep stage labels for each data point, with values in {0, 1, 2, 3, 4}
    """
    sca = plt.scatter(y_red[:, 0], y_red[:, 1], c=l_all, cmap=CM, alpha=1, marker='.', s=0.1)
    if auto_cbar:
        cbar = plt.colorbar(ticks=np.r_[:4:11j][1::2], fraction=0.05, pad=0.02)
        cbar.set_ticklabels(['W', 'N1', 'N2', 'N3', 'R'])

    plt.gca().set_aspect('equal', adjustable='datalim')
    plt.xlabel('UMAP 1')
    plt.ylabel('UMAP 2')
    return sca

def umap_animation(yr_pt, l_pt, y_red, l_all, start_epoch=4000):
    """
    create an animation of a patient's trajectory in UMAP space over time, with a subplot showing sleep stage labels

    :type yr_pt: np.ndarray
    :param yr_pt: array of shape (n_samples, 2) representing the patient's trajectory in UMAP space

    :type l_pt: np.ndarray
    :param l_pt: array of shape (n_samples,) containing sleep stage labels for the patient,
    with values in {0, 1, 2, 3, 4}

    :type y_red: np.ndarray
    :param y_red: array of shape (n_samples, 2) representing UMAP-reduced data points for the entire test set,
    used for the background scatter plot

    :type l_all: np.ndarray
    :param l_all: array of shape (n_samples,) containing sleep stage labels for the entire test set,
    with values in {0, 1, 2, 3, 4}, used for coloring the background scatter plot

    :return: animation object that can be displayed in a Jupyter notebook or saved as a video file
    :rtype: matplotlib.animation.FuncAnimation
    """
    fig, axs = plt.subplots(2, 1, gridspec_kw={'height_ratios': [5, 1]})
    plt.sca(axs[1])
    plot_hypnogram(l_pt)
    vline = axs[1].axvline(0, color='g', lw=5)
    axs[1].yaxis.set_visible(False)
    axs[1].set_xlabel('epoch')

    plt.sca(axs[0])
    scatter_umap(y_red, l_all)

    ax = plt.gca()
    line, = ax.plot([], [], lw=2, c='k')
    point, = ax.plot([], [], 'ro')
    text = ax.text(0.02, 0.95, '', transform=ax.transAxes)

    def init():
        line.set_data([], [])
        point.set_data([], [])
        text.set_text('Epoch 0, time 0 min')
        vline.set_xdata([0])
        return line, point, text, vline

    def update(Z, trail_length=50, start_epoch=start_epoch):
        def up(f):
            frame = f % Z.shape[0] # loop back after reaching the end + start_epoch offset
            start = max(0, frame - trail_length)
            line.set_data(Z[start:frame, 0], Z[start:frame, 1])
            point.set_data([Z[frame, 0]], [Z[frame, 1]])
            text.set_text(f'Epoch {frame}, Time {frame/20:.2f} min')
            vline.set_xdata([frame])
            return line, point, text, vline
        return up

    def on_click(event):
        if event.inaxes != axs[1]:
            return

        frame = round(event.xdata)
        frame = np.clip(frame, 0, yr_pt.shape[0] - 1)
        update(yr_pt)(frame)
        fig.canvas.draw_idle()
        anim.frame_seq = iter(range(frame, yr_pt.shape[0]))

    fig.canvas.mpl_connect('button_press_event', on_click)

    anim = FuncAnimation(
        plt.gcf(),
        update(yr_pt),
        init_func=init,
        frames=np.r_[:yr_pt.shape[0]]+start_epoch,
        interval=1,
        blit=True,
    )
    return anim

def fast_save(anim:FuncAnimation, outpath:str, writer:MovieWriter, dpi:int=120) -> None:
    """
    Save a matplotlib animation to a file using a specified writer and DPI.
    """
    # fig = anim._fig
    # fig.set_dpi(dpi)

    # # the animated artists FuncAnimation updates each frame
    # line, point, text, vline = anim._func(0)   # init_func returns them; see note
    # for a in (line, point, text, vline):
    #     a.set_animated(True)

    # fig.canvas.draw()
    # bgs = [fig.canvas.copy_from_bbox(ax.bbox) for ax in fig.axes]

    # n = anim._save_count or anim.new_frame_seq().__length_hint__()
    # with writer.saving(fig, outpath, dpi):
    #     for f in tqdm(range(n), desc=f'Saving animation to {outpath}'):
    #         for bg in bgs:
    #             fig.canvas.restore_region(bg)
    #         anim._func(f)                      # runs your `up(f)` — updates artists
    #         for ax in fig.axes:
    #             for a in ax.get_children():
    #                 if getattr(a, 'get_animated', lambda: False)():
    #                     ax.draw_artist(a)
    #         for ax in fig.axes:
    #             fig.canvas.blit(ax.bbox)
    #         writer.grab_frame()

    # plt.close(fig)
    anim._fig.set_dpi(dpi)
    with tqdm(total=anim._save_count, desc=f'Saving animation to {outpath}') as pbar:
        anim.save(outpath, writer=writer, progress_callback = lambda i, n: pbar.update())


def trajectory_vector_field(
        points: np.ndarray,
        w: float,
        fs: float=1/3,
        clip_percentile: float=80,
        max_length: float=1,
        core_thresh: float=1,
        cbar:bool=True,
        use_color_scale:bool=True
    ) -> tuple:
    """
    Compute average direction vectors on a grid for a 2D trajectory.

    Args:
        points: (N, 2) array of trajectory points
        w:      grid cell width
        fs:     sampling frequency in Hz (default: 1/3 for 3-second epochs)
        clip_percentile: percentile for clipping arrow lengths (default: 80)
        max_length: maximum length for arrow lengths (default: 1)
        core_thresh: proportion of points to include in "core" region (default: 0.95)
    Returns:
        grid_centers_x: (nx,) x-coords of grid cell centers
        grid_centers_y: (ny,) y-coords of grid cell centers
        avg_dx:         (nx, ny) mean x-displacement per cell
        avg_dy:         (nx, ny) mean y-displacement per cell
    """
    # Displacements to next point (N-1 valid steps)
    xy  = points[:-1]        # (N-1, 2) origins
    dxy = np.diff(points, axis=0)*fs*60 # (N-1, 2) displacements

    x, y   = xy[:, 0], xy[:, 1]
    dx, dy = dxy[:, 0], dxy[:, 1]

    # Build bin edges aligned to w
    x_edges = np.arange(x.min(), x.max() + w, w)
    y_edges = np.arange(y.min(), y.max() + w, w)

    # binned_statistic_2d bins each point and applies a statistic per cell
    avg_dx, _, _, _ = binned_statistic_2d(x, y, dx, statistic='mean', bins=[x_edges, y_edges])
    avg_dy, _, _, _ = binned_statistic_2d(x, y, dy, statistic='mean', bins=[x_edges, y_edges])
    magnitude = np.sqrt(avg_dx**2 + avg_dy**2)

    if core_thresh!=1:
        # To focus on the "core" of the space, we can define it as the smallest region containing a certain proportion of points.
        # count points  cell
        bin_counts, _, _, _, = binned_statistic_2d(x, y, None, statistic='count', bins=[x_edges, y_edges])
        # sort in descending order
        sorted_counts = np.sort(bin_counts.ravel())[::-1]
        # find cutoff index for core region
        cutoff = np.searchsorted(np.cumsum(sorted_counts) / bin_counts.sum(), core_thresh)
        # all cells with counts less than the cutoff are outside the core, set to nan
        magnitude[bin_counts < sorted_counts[cutoff]] = np.nan
        # max magnitude for plotting


    # Normalize directions, suppress NaN cells
    with np.errstate(invalid='ignore'):
        u = avg_dx / magnitude
        v = avg_dy / magnitude

    # Cell centers (edges have len n+1, centers have len n)
    grid_centers_x = (x_edges[:-1] + x_edges[1:]) / 2
    grid_centers_y = (y_edges[:-1] + y_edges[1:]) / 2
    cx, cy = np.meshgrid(grid_centers_x, grid_centers_y, indexing='ij')

    cmax = np.nanpercentile(magnitude, clip_percentile)
    if use_color_scale:
        c_kwargs = {'cmap': 'Reds', 'clim': (0, cmax)}
        c_args = [magnitude]
    else:
        c_kwargs = {'color': "#54D234"}
        c_args = []

    q = plt.quiver(
        cx,
        cy,
        u * magnitude.clip(0, cmax)*max_length/cmax,
        v * magnitude.clip(0, cmax)*max_length/cmax,  # clip arrow lengths for better visualization
        *c_args,
        scale=1/w,           # arrow length ~ 1 cell width
        scale_units='xy',
        angles='xy',
        pivot='mid',
        **c_kwargs
    )
    if cbar and use_color_scale:
        plt.colorbar(q, label='avg. speed in space (units/min)')
    return grid_centers_x, grid_centers_y, avg_dx, avg_dy
