from typing import Any
import json
import os
import pandas
import time
import networkx
import numpy
import matplotlib.pyplot as mpyplot
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.backend_bases as mbases
import threading
import warnings
import bisect
import scipy
import functools

pandas.options.mode.copy_on_write = False
mpyplot.rcParams["pdf.fonttype"] = 42
mpyplot.rcParams["ps.fonttype"] = 42


###############################################################################
# Private constants                                                           #
###############################################################################
_LIBRARY_FOLDER_PATH = os.path.dirname(os.path.realpath(__file__))
_DEFAULT_CONFIG_PATH = os.path.join(_LIBRARY_FOLDER_PATH, "default.json")


################################################################################
# Public functions                                                             #
################################################################################
def load_config(path):
    """Load configuration from a JSON file.

    Args:
        path (str): Path to the JSON file.

    Returns:
        dict[str, Any]: Configuration.
    """
    with open(_DEFAULT_CONFIG_PATH, encoding="utf-8") as file:
        config = json.load(file)

    if path is not None:
        with open(path, encoding="utf-8") as file:
            config = _deep_update(json.load(file), config)
        column_mappings = config["data"]["mappings"]["column"]
        columns_to_drop = set()
        for original_column, column in column_mappings.items():
            if original_column != column:
                columns_to_drop.add(column)
        for column in columns_to_drop:
            del column_mappings[column]
        activity_mappings = config["data"]["mappings"]["activity"]
        activities_to_drop = set()
        for original_activity, activity in activity_mappings.items():
            if original_activity != activity:
                activities_to_drop.add(activity)
        for activity in activities_to_drop:
            del activity_mappings[activity]

    return config


def load_log(config):
    """Load an event log from a CSV file.

    Args:
        config (dict[str, Any]): Configuration.

    Returns:
        pandas.DataFrame: Event log.
    """
    columns = ["time", "station", "part", "activity"]
    head = pandas.DataFrame(columns=pandas.Index(columns))
    head.loc[-1] = {column: (-1.0 if column == "time" else None) for column in columns}

    path = os.path.normpath(os.path.join(config["work_path"], config["data"]["path"]))
    column_mappings = config["data"]["mappings"]["column"]
    original_columns = column_mappings.keys()
    dtypes = {original_column: str
              for original_column, column in column_mappings.items()
              if column != "time"}
    body = pandas.read_csv(path, usecols=original_columns, dtype=dtypes,
                           na_filter=False)
    body.rename(columns=column_mappings, inplace=True)

    activity_mappings = config["data"]["mappings"]["activity"]
    original_activities = activity_mappings.keys()
    indices_to_drop = body[~body["activity"].isin(original_activities)].index
    body.drop(index=indices_to_drop, inplace=True)
    body.reset_index(drop=True, inplace=True)
    body.replace(to_replace={"activity": activity_mappings}, inplace=True)
    if pandas.api.types.is_numeric_dtype(body["time"].dtype):
        body["time"] = body["time"].map(lambda t: pandas.to_datetime(t, unit="s"))
    elif pandas.api.types.is_string_dtype(body["time"].dtype):
        body["time"] = body["time"].map(lambda t: pandas.to_datetime(t))
    else:
        raise RuntimeError("Unsupported time format")
    body["time"] = body["time"].map(lambda t: t.timestamp())
    body.sort_values(by="time", inplace=True, kind="stable")

    log = pandas.concat([head, body])
    return log


def generate_model(log, config):
    """Generate a graph model from an event log.

    Args:
        log (pandas.DataFrame): Event log.
        config (dict[str, Any]): Configuration.

    Returns:
        networkx.DiGraph: Graph model.
    """
    start_time = time.time()
    model = networkx.DiGraph(name=config["name"], version=config["version"])
    part_sublogs = _extract_sublogs(log)
    _detect_topology(model, part_sublogs, log)
    window = [-1, len(log) - 1]
    _reconstruct_states(model, part_sublogs, log, window)
    _estimate_capacities(model, log, window)
    _estimate_processing_times(model, part_sublogs, log, window, config)
    _estimate_transfer_times(model, part_sublogs, log, window, config)
    _infer_decisive_events(model, part_sublogs, log, window)
    _identify_queueing_policies(model, part_sublogs, log, window, config)
    _identify_routing_policies(model, part_sublogs, log, window, config)
    _estimate_wip_limits(model, log, window)
    model.graph["time_spent"] = time.time() - start_time
    return model


def save_model(model, config):
    """Save a graph model as a JSON file.

    Args:
        model (networkx.DiGraph): Graph model.
        config (dict[str, Any]): Configuration.
    """
    path = os.path.normpath(os.path.join(config["work_path"], config["model"]["path"]))
    stream = networkx.readwrite.json_graph.adjacency_data(model)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(stream, file, indent=4)


def load_model(config):
    """Load a graph model from a JSON file.

    Args:
        config (dict[str, Any]): Configuration.

    Returns:
        networkx.DiGraph: Graph model.
    """
    path = os.path.normpath(os.path.join(config["work_path"], config["model"]["path"]))
    with open(path, encoding="utf-8") as file:
        stream = json.load(file)
    model = networkx.readwrite.json_graph.adjacency_graph(stream)
    return model


def show_model(model,
               layout=lambda g: networkx.nx_agraph.graphviz_layout(g, prog="circo")):
    """Show a graph model in interactive figures.

    Args:
        model (networkx.DiGraph): Graph model.
        layout ((networkx.DiGraph) -> dict[Hashable, tuple]): Layout function.
    """
    name = model.graph["name"]
    version = model.graph["version"]
    wip_limits = model.graph["wip_limits"]
    submodels = list(networkx.weakly_connected_components(model))

    figure, axes = mpyplot.subplots()
    window_title = "Graph Model"
    figure.canvas.manager.set_window_title(window_title)
    axes_title = name + " (" + version + ")" if version else name
    axes.set_title(axes_title, fontsize=10.0)
    pos = layout(model)
    cmap = mpyplot.get_cmap("gist_rainbow")
    black = mcolors.to_rgba_array("black")
    colors = cmap(numpy.linspace(0.0, 1.0, len(submodels)))
    colors = [colors[c].reshape(1, -1) for c in range(len(colors))]

    stations = list(model.nodes.keys())
    paths = list()
    for station in stations:
        for m in range(len(submodels)):
            if station in submodels[m]:
                path = networkx.draw_networkx_nodes(model, pos,
                                                    nodelist=[station],
                                                    node_color=colors[m],
                                                    edgecolors=black)
                paths.append(path)
                break

    connections = list(model.edges.keys())
    patches = list()
    for connection in connections:
        for m in range(len(submodels)):
            if connection[0] in submodels[m]:
                patch = networkx.draw_networkx_edges(model, pos,
                                                     edgelist=[connection],
                                                     edge_color=colors[m],
                                                     arrowsize=20)
                patch[0].set_edgecolor(black[0])
                patches.append(patch[0])
                break
    networkx.draw_networkx_labels(model, pos, font_size=8)

    handles = list()
    labels = list()
    for m in range(len(submodels)):
        handles.append(mpatches.Rectangle((0.0, 0.0), 0.0, 0.0, color=colors[m]))
        labels.append(f"{wip_limits[m]}")
    axes.legend(handles, labels, fontsize=8.0, title="WIP Limit",
                title_fontsize=8.0)

    focus = None
    lock = threading.Lock()
    annotation = axes.annotate("", xy=(0.0, 0.0), xytext=(0.0, 0.0),
                               textcoords="offset points",
                               arrowprops={"arrowstyle": "-",
                                           "linestyle": "--"},
                               bbox={"boxstyle": "round",
                                     "edgecolor": "lightgray",
                                     "facecolor": "white"},
                               fontsize=8.0, multialignment="left",
                               visible=False, zorder=6.0)
    cdf_figure_num = 0

    def handle_mouse_motion(event):
        """Handle a mouse motion in the main figure.

        Args:
            event (mbases.Event): Mouse motion event.
        """
        if not isinstance(event, mbases.MouseEvent):
            return
        nonlocal focus
        nonlocal cdf_figure_num
        is_inside = False
        text = ""
        for p in range(len(paths)):
            if is_inside:
                break
            is_inside, _ = paths[p].contains(event)
            if is_inside:
                station_ = str(stations[p])
                with lock:
                    if focus == station_:
                        return
                    focus = station_
                attributes = model.nodes[station_]
                annotation.xy = (pos[station_][0], pos[station_][1])
                text += "Station: " + str(station_) + "\n"
                text += "Buffer Capacity: "
                text += get_display_text(attributes["buffer_capacity"], " " * 4) + "\n"
                text += "Machine Capacity: "
                text += get_display_text(attributes["machine_capacity"], " " * 4) + "\n"
                text += "Processing Time: "
                text += get_display_text(attributes["processing_time"], " " * 4) + "\n"
                text += "Queueing Policy: "
                text += get_display_text(attributes["queueing_policy"], " " * 4) + "\n"
                text += "Routing Policy: "
                text += get_display_text(attributes["routing_policy"], " " * 4)
                if not mpyplot.fignum_exists(cdf_figure_num):
                    cdf_figure_num = create_cdf_figure()
                cdf_axes = mpyplot.figure(num=cdf_figure_num).axes[0]
                if len(cdf_axes.lines) > 2:
                    cdf_axes.lines[2].remove()
                cdf_axes_title = "Processing Time CDF at Station " + station_
                cdf_axes.set_title(cdf_axes_title, fontsize=10.0)
                cdf = attributes["processing_time"]["cdf"]
                warnings.simplefilter("ignore", category=UserWarning)
                cdf_axes.set_xlim(left=cdf[0][0], right=cdf[-1][0])
                warnings.simplefilter("default", category=UserWarning)
                cdf_axes.set_ylim(bottom=0.0, top=1.2)
                cdf_axes.step(*zip(*cdf), where="post", color="tab:blue",
                              linewidth=1.0)
        for p in range(len(patches)):
            if is_inside:
                break
            is_inside, _ = patches[p].contains(event, radius=5.0)
            if is_inside:
                connection_ = connections[p]
                with lock:
                    if focus == connection_:
                        return
                    focus = connection_
                attributes = model.edges[connection_]
                origin_xy = pos[connection_[0]]
                destination_xy = pos[connection_[1]]
                annotation.xy = ((origin_xy[0] + destination_xy[0]) / 2,
                                 (origin_xy[1] + destination_xy[1]) / 2)
                text += "Origin Station: " + str(connection_[0]) + "\n"
                text += "Destination Station: " + str(connection_[1]) + "\n"
                text += "Transfer Time: "
                text += get_display_text(attributes["transfer_time"], " " * 4) + "\n"
                if not mpyplot.fignum_exists(cdf_figure_num):
                    cdf_figure_num = create_cdf_figure()
                cdf_axes = mpyplot.figure(num=cdf_figure_num).axes[0]
                if len(cdf_axes.lines) > 2:
                    cdf_axes.lines[2].remove()
                cdf_axes_title = "Transfer Time CDF on Connection (" \
                    + connection_[0] + ", " + connection_[1] + ")"
                cdf_axes.set_title(cdf_axes_title, fontsize=10.0)
                cdf = attributes["transfer_time"]["cdf"]
                warnings.simplefilter("ignore", category=UserWarning)
                cdf_axes.set_xlim(left=cdf[0][0], right=cdf[-1][0])
                warnings.simplefilter("default", category=UserWarning)
                cdf_axes.set_ylim(bottom=0.0, top=1.2)
                cdf_axes.step(*zip(*cdf), where="post", color="tab:blue",
                              linewidth=1.0)
        if is_inside:
            point_xy = axes.transData.transform(annotation.xy)
            center_xy = figure.transFigure.transform((0.5, 0.5))
            if point_xy[0] <= center_xy[0]:
                annotation.set(horizontalalignment="left")
            else:
                annotation.set(horizontalalignment="right")
            if point_xy[1] <= center_xy[1] - 30.0:
                annotation.xyann = (0.0, 30.0)
                annotation.set(verticalalignment="bottom")
            else:
                annotation.xyann = (0.0, -30.0)
                annotation.set(verticalalignment="top")
            annotation.set_text(text)
            annotation.set_visible(True)
        else:
            with lock:
                focus = None
            if annotation.get_visible():
                annotation.set_visible(False)

    ignored_keys = {"cdf"}
    display_names = {"mean": "Mean", "std": "Standard Deviation",
                     "type": "Type", "parameters": "Parameters"}

    def get_display_text(value, indent):
        """Get the display text of an attribute value.

        Args:
            value (Any): Attribute value.
            indent (str): Initial indent.

        Returns:
            str: Display text.
        """
        text = ""
        if isinstance(value, list):
            for item in value:
                text += "\n" + indent
                text += "- " + get_display_text(item, indent + " " * 2)
        elif isinstance(value, dict):
            for key in value.keys():
                if key in ignored_keys:
                    continue
                text += "\n" + indent
                text += display_names[key] if key in display_names.keys() else str(key)
                text += ": " + get_display_text(value[key], indent + " " * 4)
        elif isinstance(value, float) or isinstance(value, numpy.floating):
            text += f"{float(value):.2f}"
        else:
            text += str(value)
        return text

    def create_cdf_figure():
        """Create a new CDF figure.

        Returns:
            int: Figure number.
        """
        cdf_figure, cdf_axes = mpyplot.subplots()
        cdf_window_title = "Processing/Transfer Time CDF"
        cdf_figure.canvas.manager.set_window_title(cdf_window_title)
        cdf_axes.axhline(color="black", linestyle="--", linewidth=1.0,
                         visible=False)
        cdf_axes.axvline(color="black", linestyle="--", linewidth=1.0,
                         visible=False)
        cdf_axes.text(0.02, 0.975, "",
                      bbox={"boxstyle": "round",
                            "edgecolor": "lightgray",
                            "facecolor": "white"},
                      fontsize=8.0, verticalalignment="top",
                      transform=cdf_axes.transAxes)
        cdf_figure.canvas.mpl_connect("motion_notify_event",
                                      handle_cdf_mouse_motion)
        return cdf_figure.number

    def handle_cdf_mouse_motion(event):
        """Handle a mouse motion in the CDF figure.

        Args:
            event (mbases.Event): Mouse motion event.
        """
        if not isinstance(event, mbases.MouseEvent):
            return
        cdf_axes = mpyplot.figure(num=cdf_figure_num).axes[0]
        if event.inaxes:
            cdf_xdata, cdf_ydata = cdf_axes.lines[2].get_data()
            cdf_xdata = numpy.asarray(cdf_xdata, dtype=float)
            cdf_ydata = numpy.asarray(cdf_ydata, dtype=float)
            if event.xdata <= cdf_xdata[0]:
                p = 0
            else:
                p = bisect.bisect_right(cdf_xdata, event.xdata)
                p = min(p, len(cdf_xdata) - 1)
            cdf_axes.lines[0].set_ydata([cdf_ydata[p]])
            cdf_axes.lines[1].set_xdata([cdf_xdata[p]])
            cdf_axes.lines[0].set_visible(True)
            cdf_axes.lines[1].set_visible(True)
            text = ""
            text += f"Quantile: {cdf_xdata[p]:.2f}\n"
            text += f"Probability: {cdf_ydata[p]:.2f}"
            cdf_axes.texts[0].set_text(text)
            cdf_axes.texts[0].set_visible(True)
        else:
            if cdf_axes.lines[0].get_visible():
                cdf_axes.lines[0].set_visible(False)
            if cdf_axes.lines[1].get_visible():
                cdf_axes.lines[1].set_visible(False)
            if cdf_axes.texts[0].get_visible():
                cdf_axes.texts[0].set_visible(False)

    figure.canvas.mpl_connect("motion_notify_event", handle_mouse_motion)
    mpyplot.ion()
    mpyplot.show(block=True)


################################################################################
# Private functions                                                            #
################################################################################
def _deep_copy(source):
    """Make a deep copy of a JSON-like object.

    Args:
        source (Any): Source object.

    Returns:
        Any: Target object.
    """
    if isinstance(source, list):
        target = list()
        for item in source:
            target.append(_deep_copy(item))
    elif isinstance(source, dict):
        target = dict()
        for key in source.keys():
            target[key] = _deep_copy(source[key])
    else:
        target = source
    return target


def _deep_update(source, target):
    """Make a deep update of a JSON-like object.

    Args:
        source (Any): Source object.
        target (Any): Target object.

    Returns:
        Any: Target object.
    """
    if isinstance(source, list) and isinstance(target, list):
        for index in range(len(source)):
            if index < len(target):
                target[index] = _deep_update(source[index], target[index])
            else:
                target.append(_deep_copy(source[index]))
    elif isinstance(source, dict) and isinstance(target, dict):
        for key in source.keys():
            if key in target.keys():
                target[key] = _deep_update(source[key], target[key])
            else:
                target[key] = _deep_copy(source[key])
    else:
        target = _deep_copy(source)
    return target


def _extract_sublogs(log):
    """Extract the sublogs of parts.

    Args:
        log (pandas.DataFrame): Event log.

    Returns:
        dict[str, pandas.DataFrame]: Part sublogs.
    """
    parts = log["part"].unique()
    parts = parts[pandas.notnull(parts)]
    part_sublogs = dict()
    for part in parts:
        sublog = log[log["part"] == part].copy()
        part_sublogs[part] = sublog
    return part_sublogs


def _detect_topology(model, part_sublogs, log):
    """Detect the topology of the system.

    Args:
        model (networkx.DiGraph): Graph model.
        part_sublogs (dict[str, pandas.DataFrame]): Part sublogs.
        log (pandas.DataFrame): Event log.
    """
    stations = log["station"].unique()
    stations = stations[pandas.notnull(stations)]
    for station in stations:
        model.add_node(station)

    connections = set()
    for sublog in part_sublogs.values():
        previous_station = None
        for j in range(len(sublog)):
            event = sublog.iloc[j]
            station = event["station"]
            activity = event["activity"]
            if activity == "ENTER":
                if previous_station is not None:
                    connection = (previous_station, station)
                    connections.add(connection)
                    previous_station = None
            else:
                previous_station = station
    for connection in connections:
        model.add_edge(*connection)

    for station in stations:
        model.nodes[station]["is_source"] = (model.in_degree[station] <= 0)
        model.nodes[station]["is_sink"] = (model.out_degree[station] <= 0)
        model.nodes[station]["buffer_capacity"] = 0
        model.nodes[station]["machine_capacity"] = 0
        model.nodes[station]["processing_time"] = dict()
        model.nodes[station]["processing_time"]["mean"] = 0.0
        model.nodes[station]["processing_time"]["std"] = 0.0
        model.nodes[station]["processing_time"]["cdf"] = [[0.0, 1.0]]
        model.nodes[station]["queueing_policy"] = None
        model.nodes[station]["routing_policy"] = None

    for connection in connections:
        model.edges[connection]["transfer_time"] = dict()
        model.edges[connection]["transfer_time"]["mean"] = 0.0
        model.edges[connection]["transfer_time"]["std"] = 0.0
        model.edges[connection]["transfer_time"]["cdf"] = [[0.0, 1.0]]

    submodels = list(networkx.weakly_connected_components(model))
    model.graph["wip_limits"] = [0 for _ in range(len(submodels))]


def _reconstruct_states(model, part_sublogs, log, window):
    """Reconstruct the system state after each event.

    Args:
        model (networkx.DiGraph): Graph model.
        part_sublogs (dict[str, pandas.DataFrame]): Part sublogs.
        log (pandas.DataFrame): Event log.
        window list[int]: Definite window.
    """
    for sublog in part_sublogs.values():
        i = sublog.index[-1]
        event = log.loc[i]
        station = event["station"]
        activity = event["activity"]
        if not model.nodes[station]["is_sink"] and activity == "EXIT":
            if i < window[1]:
                window[1] = i

    log["full_state"] = None
    log["dense_state"] = None
    for i in range(window[0], window[1]):
        log.at[i, "full_state"] = _create_full_state(model)
        log.at[i, "dense_state"] = _create_dense_state(model)
    for sublog in part_sublogs.values():
        sublog["full_state"] = None
        sublog.update(log["full_state"])
        sublog["dense_state"] = None
        sublog.update(log["dense_state"])

    event = log.loc[window[0]]
    full_state = event["full_state"]
    dense_state = event["dense_state"]
    stations = model.nodes.keys()
    index_lookup = {station: list() for station in stations}
    for sublog in part_sublogs.values():
        for j in range(len(sublog)):
            i = sublog.index[j]
            if i <= window[0]:
                continue
            if i >= window[1]:
                break
            event = sublog.iloc[j]
            station = event["station"]
            part = event["part"]
            activity = event["activity"]
            if activity == "ENTER":
                if not model.nodes[station]["is_source"]:
                    full_state[station]["B"].append(part)
                    index_lookup[station].append(i)
            else:
                full_state[station]["M"].add(part)
            _squeeze_state(full_state, dense_state)
            break

    last_full_state = full_state
    for i_1 in range(window[0] + 1, window[1]):
        event = log.loc[i_1]
        station = event["station"]
        part = event["part"]
        activity = event["activity"]
        full_state = event["full_state"]
        dense_state = event["dense_state"]
        _copy_full_state(last_full_state, full_state)
        if model.nodes[station]["is_source"] and activity == "ENTER":
            full_state[station]["M"].add(part)
        elif not model.nodes[station]["is_source"] and activity == "ENTER":
            full_state[station]["B"].pop(0)
            full_state[station]["M"].add(part)
            index_lookup[station].pop(0)
        elif not model.nodes[station]["is_sink"] and activity == "EXIT":
            sublog = part_sublogs[part]
            j_2 = sublog.index.get_loc(i_1) + 1
            i_2 = sublog.index[j_2]
            next_station = log.at[i_2, "station"]
            part_position = bisect.bisect_right(index_lookup[next_station], i_2)
            full_state[station]["M"].remove(part)
            full_state[next_station]["B"].insert(part_position, part)
            index_lookup[next_station].insert(part_position, i_2)
        elif model.nodes[station]["is_sink"] and activity == "EXIT":
            full_state[station]["M"].remove(part)
        _squeeze_state(full_state, dense_state)
        last_full_state = full_state


def _create_full_state(model):
    """Create a new full state.

    Args:
        model (networkx.DiGraph): Graph model.

    Returns:
        dict[str, dict[str, list[str] | set[str]]]: Full state.
    """
    state = dict()
    for station in model.nodes.keys():
        state[station] = dict()
        for location in ["B", "M"]:
            if location == "B":
                state[station][location] = list()
            else:
                state[station][location] = set()
    return state


def _create_dense_state(model):
    """Create a new dense state.

    Args:
        model (networkx.DiGraph): Graph model.

    Returns:
        dict[str, dict[str, dict[str, int]]]: Dense state.
    """
    state = dict()
    for station in model.nodes.keys():
        state[station] = dict()
        for location in ["B", "M"]:
            state[station][location] = 0
    return state


def _copy_full_state(source_state, target_state):
    """Copy one full state to another.

    Args:
        source_state (dict[str, dict[str, list[str] | set[str]]]): Source state.
        target_state (dict[str, dict[str, list[str] | set[str]]]): Target state.
    """
    for station in source_state.keys():
        for location in source_state[station].keys():
            target_state[station][location].clear()
            if location == "B":
                target_state[station][location].extend(source_state[station][location])
            else:
                target_state[station][location].update(source_state[station][location])


def _copy_dense_state(source_state, target_state):
    """Copy one dense state to another.

    Args:
        source_state (dict[str, dict[str, int]]): Source state.
        target_state (dict[str, dict[str, int]]): Target state.
    """
    for station in source_state.keys():
        for location in source_state[station].keys():
            target_state[station][location] = source_state[station][location]


def _squeeze_state(source_state, target_state):
    """Squeeze a full state to a dense one.

    Args:
        source_state (dict[str, dict[str, list[str] | set[str]]]): Source state.
        target_state (dict[str, dict[str, int]]): Target state.
    """
    for station in source_state.keys():
        for location in source_state[station].keys():
            target_state[station][location] = len(source_state[station][location])


def _estimate_capacities(model, log, window):
    """Estimate the buffer and machine capacities at each station.

    Args:
        model (networkx.DiGraph): Graph model.
        log (pandas.DataFrame): Event log.
        window (list[int]): Definite window.
    """
    stations = model.nodes.keys()
    capacities = dict.fromkeys(stations, 0)
    for i in range(window[0], window[1]):
        dense_state = log.at[i, "dense_state"]
        for station, attributes in model.nodes.items():
            capacities[station] = max(dense_state[station]["B"]
                                      + dense_state[station]["M"],
                                      capacities[station])
            attributes["machine_capacity"] = max(dense_state[station]["M"],
                                                 attributes["machine_capacity"])
    for station, attributes in model.nodes.items():
        attributes["buffer_capacity"] = capacities[station] \
            - attributes["machine_capacity"]


def _estimate_processing_times(model, part_sublogs, log, window, config):
    """Estimate the processing time at each station.

    Args:
        model (networkx.DiGraph): Graph model.
        part_sublogs (dict[str, pandas.DataFrame]): Part sublogs.
        log (pandas.DataFrame): Event log.
        window (list[int]): Definite window.
        config (dict[str, Any]): Configuration.
    """
    samples = {station: list() for station in model.nodes.keys()}
    for sublog in part_sublogs.values():
        for j in range(1, len(sublog)):
            i = sublog.index[j]
            if i <= window[0]:
                continue
            if i >= window[1]:
                break
            event = sublog.iloc[j]
            activity = event["activity"]
            if activity == "ENTER":
                continue
            exit_event = event
            enter_event = sublog.iloc[j - 1]
            observation = exit_event["time"] - enter_event["time"]
            is_blocked = False
            station = event["station"]
            if not model.nodes[station]["is_sink"]:
                next_station = sublog.iloc[j + 1]["station"]
                station_state = event["dense_state"][next_station]["B"] \
                    + event["dense_state"][next_station]["M"]
                station_capacity = model.nodes[next_station]["buffer_capacity"] \
                    + model.nodes[next_station]["machine_capacity"]
                if station_state >= station_capacity:
                    max_delay = config["model"]["delays"]["release"]
                    event = exit_event
                    while i > window[0] \
                            and exit_event["time"] - event["time"] <= max_delay:
                        i -= 1
                        event = log.loc[i]
                        station_state = event["dense_state"][next_station]["B"] \
                            + event["dense_state"][next_station]["M"]
                        if station_state >= station_capacity:
                            is_blocked = True
                            break
            if not is_blocked:
                samples[station].append(observation)

    for station, attributes in model.nodes.items():
        sample = samples[station]
        attributes["processing_time"] = _compute_sample_statistics(sample, config)


def _estimate_transfer_times(model, part_sublogs, log, window, config):
    """Estimate the transfer time on each connection.

    Args:
        model (networkx.DiGraph): Graph model.
        part_sublogs (dict[str, pandas.DataFrame]): Part sublogs.
        log (pandas.DataFrame): Event log.
        window (list[int]): Definite window.
        config (dict[str, Any]): Configuration.
    """
    samples = {connection: list() for connection in model.edges.keys()}
    for sublog in part_sublogs.values():
        for j in range(1, len(sublog)):
            i = sublog.index[j]
            if i <= window[0]:
                continue
            if i >= window[1]:
                break
            event = sublog.iloc[j]
            activity = event["activity"]
            if activity == "EXIT":
                continue
            enter_event = event
            exit_event = sublog.iloc[j - 1]
            observation = enter_event["time"] - exit_event["time"]
            is_queued = False
            station = enter_event["station"]
            previous_station = exit_event["station"]
            machine_state = event["dense_state"][station]["M"]
            machine_capacity = model.nodes[station]["machine_capacity"]
            if machine_state >= machine_capacity:
                max_delay = config["model"]["delays"]["seize"]
                event = enter_event
                while i > window[0] \
                        and enter_event["time"] - event["time"] <= max_delay:
                    i -= 1
                    event = log.loc[i]
                    machine_state = event["dense_state"][station]["M"]
                    if machine_state >= machine_capacity:
                        is_queued = True
                        break
            if not is_queued:
                connection = (previous_station, station)
                samples[connection].append(observation)

    for connection, attributes in model.edges.items():
        sample = samples[connection]
        attributes["transfer_time"] = _compute_sample_statistics(sample, config)


def _compute_sample_statistics(sample, config):
    """Compute the statistics of a sample.

    Args:
        sample (list[float]): Input sample.
        config (dict[str, Any]): Configuration.

    Returns:
        list[list[float]]: Sample statistics.
    """
    statistics = dict()
    if len(sample) <= 0:
        statistics["mean"] = 0.0
        statistics["std"] = 0.0
        statistics["cdf"] = [[0.0, 1.0]]
    elif len(sample) == 1:
        statistics["mean"] = sample[0]
        statistics["std"] = 0.0
        statistics["cdf"] = [[sample[0], 1.0]]
    else:
        sample = numpy.asarray(sample)
        sample.sort()
        cdf = scipy.stats.ecdf(sample).cdf
        lower_cutoff = config["model"]["sampling"]["cutoffs"][0]
        upper_cutoff = config["model"]["sampling"]["cutoffs"][1]
        min_cdf_index = cdf.probabilities.searchsorted(lower_cutoff, side="left")
        max_cdf_index = cdf.probabilities.searchsorted(upper_cutoff, side="right") - 1
        min_quantile = cdf.quantiles[min_cdf_index]
        max_quantile = cdf.quantiles[max_cdf_index]
        min_sample_index = sample.searchsorted(min_quantile, side="left")
        max_sample_index = sample.searchsorted(max_quantile, side="right") - 1
        sample = sample[min_sample_index:max_sample_index + 1]

        statistics["mean"] = float(sample.mean())
        statistics["std"] = float(sample.std(ddof=1))
        cdf = scipy.stats.ecdf(sample).cdf
        max_cdf_points = config["model"]["sampling"]["cdf_points"]
        if max_cdf_points < 0 or len(cdf.quantiles) <= max_cdf_points:
            quantiles = cdf.quantiles
            probabilities = cdf.probabilities
        else:
            grid_edges = numpy.linspace(cdf.probabilities[0],
                                        cdf.probabilities[-1],
                                        num=max_cdf_points)
            left_indices = cdf.probabilities.searchsorted(grid_edges, side="right") - 1
            right_indices = cdf.probabilities.searchsorted(grid_edges, side="left")
            grid_indices = numpy.zeros(grid_edges.shape, dtype=int)
            for p in range(max_cdf_points):
                left_delta = grid_edges[p] - cdf.probabilities[left_indices[p]]
                right_delta = cdf.probabilities[right_indices[p]] - grid_edges[p]
                if left_delta <= right_delta:
                    grid_indices[p] = left_indices[p]
                else:
                    grid_indices[p] = right_indices[p]
            unique_indices = numpy.unique(grid_indices)
            quantiles = cdf.quantiles[unique_indices]
            probabilities = cdf.probabilities[unique_indices]
        statistics["cdf"] = [[float(point[0]), float(point[1])]
                             for point in zip(quantiles, probabilities)]

    return statistics


def _infer_decisive_events(model, part_sublogs, log, window):
    """Infer decisive events over the event log.

    Args:
        model (networkx.DiGraph): Graph model.
        part_sublogs (dict[str, pandas.DataFrame]): Part sublogs.
        log (pandas.DataFrame): Event log.
        window (list[int]): Definite window.
    """
    log["auxiliary_index"] = log.index.astype("float")
    for sublog in part_sublogs.values():
        for j in range(1, len(sublog)):
            i = sublog.index[j]
            if i <= window[0]:
                continue
            if i >= window[1]:
                break
            event = sublog.iloc[j]
            station = event["station"]
            part = event["part"]
            activity = event["activity"]
            if activity == "ENTER":
                enter_time = event["time"]
                sublog = part_sublogs[part]
                exit_event = sublog.iloc[j - 1]
                exit_time = exit_event["time"]
                previous_station = exit_event["station"]
                transfer_time = model.edges[previous_station, station]["transfer_time"]
                queue_time = min(exit_time + transfer_time["mean"], enter_time)
                full_state = _create_full_state(model)
                dense_state = _create_dense_state(model)
                log.loc[len(log) - 1] = {"time": queue_time, "station": station,
                                         "part": part, "activity": "QUEUE",
                                         "full_state": full_state,
                                         "dense_state": dense_state,
                                         "auxiliary_index": i - 0.5}
            else:
                if model.nodes[station]["is_sink"]:
                    continue
                exit_time = event["time"]
                enter_event = sublog.iloc[j - 1]
                enter_time = enter_event["time"]
                processing_time = model.nodes[station]["processing_time"]
                route_time = min(enter_time + processing_time["mean"], exit_time)
                full_state = _create_full_state(model)
                dense_state = _create_dense_state(model)
                log.loc[len(log) - 1] = {"time": route_time, "station": station,
                                         "part": part, "activity": "ROUTE",
                                         "full_state": full_state,
                                         "dense_state": dense_state,
                                         "auxiliary_index": i - 0.5}
    log.sort_values(by=["time", "auxiliary_index"], inplace=True, kind="stable")
    log.drop(columns="auxiliary_index", inplace=True)
    log.index = range(-1, len(log) - 1)

    i = len(log) - 2
    event = log.loc[i]
    full_state = event["full_state"]
    while full_state is None:
        i -= 1
        event = log.loc[i]
        full_state = event["full_state"]
    window[1] = i + 1

    event = log.loc[window[0]]
    last_full_state = event["full_state"]
    last_dense_state = event["dense_state"]
    for i in range(window[0] + 1, window[1]):
        event = log.loc[i]
        activity = event["activity"]
        full_state = event["full_state"]
        dense_state = event["dense_state"]
        if activity in ["QUEUE", "ROUTE"]:
            _copy_full_state(last_full_state, full_state)
            _copy_dense_state(last_dense_state, dense_state)
        last_full_state = full_state
        last_dense_state = dense_state

    for part in part_sublogs.keys():
        sublog = log[log["part"] == part].copy()
        part_sublogs[part] = sublog


def _identify_queueing_policies(model, part_sublogs, log, window, config):
    """Identify the queueing policy at each station.

    Args:
        model (networkx.DiGraph): Graph model.
        part_sublogs (dict): Part sublogs.
        log (pandas.DataFrame): Event log.
        window (list[int]): Definite window.
        config (dict[str, Any]): Configuration.
    """
    queue_states = dict()
    index_lookup = dict()
    positions = dict()
    part_positions = dict()
    queue_lengths = dict()
    stations = model.nodes.keys()
    full_state = log.at[window[0], "full_state"]
    for station in stations:
        if model.nodes[station]["is_source"]:
            continue
        queue_states[station] = list()
        index_lookup[station] = list()
        for part in full_state[station]["B"]:
            queue_states[station].append(part)
            sublog = part_sublogs[part]
            for j in range(len(sublog)):
                i = sublog.index[j]
                if i <= window[0]:
                    continue
                if i >= window[1]:
                    break
                index_lookup[station].append(i)
                break
        buffer_capacity = model.nodes[station]["buffer_capacity"]
        machine_capacity = model.nodes[station]["machine_capacity"]
        positions[station] = set(range(buffer_capacity + machine_capacity))
        part_positions[station] = list()
        queue_lengths[station] = list()

    for i_1 in range(window[0] + 1, window[1]):
        event = log.loc[i_1]
        station = event["station"]
        part = event["part"]
        activity = event["activity"]
        if model.nodes[station]["is_source"]:
            continue
        if activity == "QUEUE":
            sublog = part_sublogs[part]
            j_2 = sublog.index.get_loc(i_1) + 1
            i_2 = sublog.index[j_2]
            part_position = bisect.bisect_right(index_lookup[station], i_2)
            part_positions[station].append(part_position)
            queue_length = len(queue_states[station])
            queue_lengths[station].append(queue_length)
            queue_states[station].insert(part_position, part)
            index_lookup[station].insert(part_position, i_2)
        elif activity == "ENTER":
            queue_states[station].pop(0)
            index_lookup[station].pop(0)

    policies = ["FIFO", "LIFO", "RANDOM"]
    conformities = [0.0 for _ in policies]
    min_conformity = config["model"]["queueing"]["conformity"]
    for station in stations:
        if model.nodes[station]["is_source"]:
            continue
        conformities[0] = _compute_policy_conformity(lambda c, p_:
                                                     _fifo_queueing(None, c, p_),
                                                     positions[station],
                                                     part_positions[station],
                                                     queue_lengths[station])
        conformities[1] = _compute_policy_conformity(lambda c, p_:
                                                     _lifo_queueing(None, c, p_),
                                                     positions[station],
                                                     part_positions[station],
                                                     [None for _ in part_positions[station]])
        conformities[2] = _compute_policy_conformity(lambda c, p_:
                                                     _random_queueing(None, c, p_),
                                                     positions[station],
                                                     part_positions[station],
                                                     queue_lengths[station])

        best_policy = None
        best_conformity = -1.0
        for p in range(len(policies)):
            if best_conformity < conformities[p]:
                best_policy = policies[p]
                best_conformity = conformities[p]
        if best_conformity < min_conformity:
            best_policy = "UNKNOWN"
        model.nodes[station]["queueing_policy"] = best_policy


def _identify_routing_policies(model, part_sublogs, log, window, config):
    """Identify the routing policy at each station.

    Args:
        model (networkx.DiGraph): Graph model.
        part_sublogs (dict[str, pandas.DataFrame]): Part sublogs.
        log (pandas.DataFrame): Event log.
        window (list[int]): Definite window.
        config (dict[str, Any]): Configuration.
    """
    successors = dict()
    destinations = dict()
    successor_states = dict()
    successor_saturated = dict()
    saturate_frequencies = dict()
    choose_frequencies = dict()
    stations = model.nodes.keys()
    for station in stations:
        if model.nodes[station]["is_sink"]:
            continue
        successors[station] = set(model.successors(station))
        destinations[station] = list()
        successor_states[station] = list()
        successor_saturated[station] = list()
        saturate_frequencies[station] = dict()
        choose_frequencies[station] = dict()
        for successor in successors[station]:
            saturate_frequencies[station][successor] = \
                dict.fromkeys(successors[station], 0)
            choose_frequencies[station][successor] = 0

    for i_1 in range(window[0] + 1, window[1]):
        event = log.loc[i_1]
        station = event["station"]
        part = event["part"]
        activity = event["activity"]
        dense_state = event["dense_state"]
        if model.nodes[station]["is_sink"] or activity != "ROUTE":
            continue
        sublog = part_sublogs[part]
        j_2 = sublog.index.get_loc(i_1) + 2
        i_2 = sublog.index[j_2]
        enter_event = log.loc[i_2]
        destination = enter_event["station"]
        destinations[station].append(destination)
        successor_states[station].append(dict.fromkeys(successors[station], 0))
        successor_saturated[station].append(dict.fromkeys(successors[station], False))
        for successor in successors[station]:
            successor_state = dense_state[successor]["B"] \
                + dense_state[successor]["M"]
            successor_capacity = model.nodes[successor]["buffer_capacity"] \
                + model.nodes[successor]["machine_capacity"]
            successor_states[station][-1][successor] = successor_state
            if successor_state >= successor_capacity:
                successor_saturated[station][-1][successor] = True
                saturate_frequencies[station][destination][successor] += 1
        choose_frequencies[station][destination] += 1

    saturate_probabilities = dict()
    choose_probabilities = dict()
    for station in stations:
        if model.nodes[station]["is_sink"]:
            continue
        saturate_probabilities[station] = dict()
        choose_probabilities[station] = dict()
        for destination in successors[station]:
            saturate_probabilities[station][destination] \
                = dict.fromkeys(successors[station], 0.0)
            if choose_frequencies[station][destination] > 0:
                for successor in successors[station]:
                    saturate_probabilities[station][destination][successor] \
                        = saturate_frequencies[station][destination][successor] \
                        / choose_frequencies[station][destination]
            choose_probabilities[station][destination] = 0.0
            total_frequency = sum(choose_frequencies[station].values())
            if total_frequency > 0:
                choose_probabilities[station][destination] \
                    = choose_frequencies[station][destination] / total_frequency

    max_period = config["model"]["routing"]["period"]
    min_conformity = config["model"]["routing"]["conformity"]
    for station in stations:
        if model.nodes[station]["is_sink"]:
            continue
        if len(successors[station]) == 1:
            successor = next(iter(successors[station]))
            model.nodes[station]["routing_policy"] = {"type": "PATTERN",
                                                      "parameters": [successor]}
            continue

        policies: list[dict[str, Any]] = [{"type": "PATTERN", "parameters": None},
                                          {"type": "PRIORITY", "parameters": None},
                                          {"type": "JSQ", "parameters": None}]
        conformities = [0.0 for _ in policies]

        best_pattern = None
        best_conformity = -1.0
        for period in range(1, max_period):
            pattern = _estimate_routing_pattern(successors[station],
                                                destinations[station], period)
            successor_positions = [j % period for j in range(len(destinations[station]))]
            conformity = _compute_policy_conformity(lambda c, p_:
                                                    _pattern_routing(pattern, c, p_),
                                                    successors[station],
                                                    destinations[station],
                                                    successor_positions)
            if conformity > best_conformity:
                best_pattern = pattern
                best_conformity = conformity
        policies[0]["parameters"] = best_pattern
        conformities[0] = best_conformity

        priority = _estimate_routing_priority(successors[station],
                                              saturate_probabilities[station])
        policies[1]["parameters"] = priority
        conformities[1] = _compute_policy_conformity(lambda c, p_:
                                                     _priority_routing(priority, c, p_),
                                                     successors[station],
                                                     destinations[station],
                                                     successor_saturated[station])

        policies[2]["parameters"] = None
        conformities[2] = _compute_policy_conformity(lambda c, p_:
                                                     _jsq_routing(None, c, p_),
                                                     successors[station],
                                                     destinations[station],
                                                     successor_states[station])

        best_policy = None
        best_conformity = -1.0
        for p in range(len(policies)):
            if best_conformity < conformities[p]:
                best_policy = policies[p]
                best_conformity = conformities[p]
        if best_conformity < min_conformity:
            best_policy = {"type": "UNKNOWN",
                           "parameters": choose_probabilities[station]}
        model.nodes[station]["routing_policy"] = best_policy


def _compute_policy_conformity(policy, action_space, actions, conditions):
    """Compute the conformity of a control policy to observed cases.

    Args:
        policy ((Any, dict[Any, float]) -> None): Policy function.
        action_space (set): Action space.
        actions (list): Observed actions.
        conditions (list): Observed conditions.
    """
    num_sure_matches = 0
    num_unsure_matches = 0.0
    actual_frequencies = dict()
    expected_frequencies = dict()
    probabilities = dict()
    for action in action_space:
        actual_frequencies[action] = 0.0
        expected_frequencies[action] = 0.0
        probabilities[action] = 0.0
    for j in range(len(actions)):
        actual_action = actions[j]
        condition = conditions[j]
        policy(condition, probabilities)
        if probabilities[actual_action] >= 1.0:
            num_sure_matches += 1
        elif probabilities[actual_action] > 0.0:
            actual_frequencies[actual_action] += 1.0
            for expected_action in action_space:
                expected_frequencies[expected_action] += probabilities[expected_action]
    for action in action_space:
        num_unsure_matches += min(float(actual_frequencies[action]),
                                  float(expected_frequencies[action]))
    if len(conditions) <= 0:
        conformity = 0.0
    else:
        conformity = (num_sure_matches + num_unsure_matches) / len(conditions)
    return conformity


def _fifo_queueing(parameters, condition, probabilities):
    """Function of the first-in-first-out queueing policy.

    Args:
        parameters (None): Policy parameters.
        condition (int): Current condition.
        probabilities (dict[int, float]): Action probabilities.
    """
    queue_length = condition
    positions = probabilities.keys()
    for position in positions:
        if position == queue_length:
            probabilities[position] = 1.0
        else:
            probabilities[position] = 0.0


def _lifo_queueing(parameters, condition, probabilities):
    """Function of the last-in-first-out queueing policy.

    Args:
        parameters (None): Policy parameters.
        condition (None): Current condition.
        probabilities (dict[int, float]): Action probabilities.
    """
    positions = probabilities.keys()
    for position in positions:
        if position == 0:
            probabilities[position] = 1.0
        else:
            probabilities[position] = 0.0


def _random_queueing(parameters, condition, probabilities):
    """Function of the random queueing policy.

    Args:
        parameters (None): Policy parameters.
        condition (int): Current condition.
        probabilities (dict[int, float]): Action probabilities.
    """
    queue_length = condition
    positions = probabilities.keys()
    for position in positions:
        if position <= queue_length:
            probabilities[position] = 1.0 / (queue_length + 1)
        else:
            probabilities[position] = 0.0


def _estimate_routing_pattern(successors, destinations, period):
    """Estimate the routing pattern from sequential destinations.

    Args:
        successors (set[str]): Unique successors.
        destinations (list[str]): Sequential destinations.
        period (int): Pattern period.

    Returns:
        list[str]: Routing pattern.
    """
    frequencies = [{successor: 0 for successor in successors} for _ in range(period)]
    for j in range(len(destinations)):
        position = j % period
        destination = destinations[j]
        frequencies[position][destination] += 1
    pattern: list[Any] = [None for _ in range(period)]
    for position in range(period):
        max_frequency = 0
        for successor in successors:
            if frequencies[position][successor] > max_frequency:
                pattern[position] = successor
                max_frequency = frequencies[position][successor]
    return pattern


def _estimate_routing_priority(successors, probabilities):
    """Estimate the routing priority from saturate probabilities.

    Args:
        successors (set[str]): Unique successors.
        probabilities (dict[str, dict[str, float]]): Saturate probabilities.

    Returns:
        dict[str, int]: Routing priority.
    """
    ordering = sorted(successors, key=functools.cmp_to_key(lambda s_1, s_2:
                      -1 if probabilities[s_1][s_2] > probabilities[s_2][s_1]
                      else 0 if probabilities[s_1][s_2] == probabilities[s_2][s_1]
                      else 1))
    priority = {ordering[s]: s + 1 for s in range(len(ordering))}
    return priority


def _pattern_routing(parameters, condition, probabilities):
    """Function of the pattern-based routing policy.

    Args:
        parameters (list[str]): Policy parameters.
        condition (int): Current condition.
        probabilities (dict[str, float]): Action probabilities.
    """
    pattern = parameters
    poll_position = condition
    successors = probabilities.keys()
    for successor in successors:
        if successor == pattern[poll_position]:
            probabilities[successor] = 1.0
        else:
            probabilities[successor] = 0.0


def _priority_routing(parameters, condition, probabilities):
    """Function of the priority-based routing policy.

    Args:
        parameters (dict[str, int]): Policy parameters.
        condition (dict[str, bool]): Current condition.
        probabilities (dict[str, float]): Action probabilities.
    """
    priority = parameters
    successor_saturated = condition
    successors = priority.keys()
    tier = 0
    choice = None
    last_choice = None
    for successor in successors:
        if not successor_saturated[successor] \
            and priority[successor] > tier:
            tier = priority[successor]
            choice = successor
        if priority[successor] <= 1:
            last_choice = choice
    if choice is None:
        choice = last_choice
    for successor in successors:
        if successor == choice:
            probabilities[successor] = 1.0
        else:
            probabilities[successor] = 0.0


def _jsq_routing(parameters, condition, probabilities):
    """Function of the join-the-shortest-queue routing policy.

    Args:
        parameters (None): Policy parameters.
        condition (dict[str, int]): Current condition.
        probabilities (dict[str, float]): Action probabilities.
    """
    successor_states = condition
    successors = probabilities.keys()
    candidates = set()
    min_state = float("inf")
    for successor in successors:
        if successor_states[successor] < min_state:
            candidates.clear()
            candidates.add(successor)
            min_state = successor_states[successor]
        elif successor_states[successor] == min_state:
            candidates.add(successor)
    for successor in successors:
        if successor in candidates:
            probabilities[successor] = 1.0 / len(candidates)
        else:
            probabilities[successor] = 0.0


def _estimate_wip_limits(model, log, window):
    """Estimate the WIP limit for each subsystem.

    Args:
        model (networkx.DiGraph): Graph model.
        log (pandas.DataFrame): Event log.
        window (list[int]): Definite window.
    """
    submodels = list(networkx.weakly_connected_components(model))
    wip_limits = model.graph["wip_limits"]
    for i in range(window[0], window[1]):
        dense_state = log.at[i, "dense_state"]
        for m in range(len(submodels)):
            submodel = submodels[m]
            wip = 0
            for station in submodel:
                wip += dense_state[station]["B"]
                wip += dense_state[station]["M"]
                wip_limits[m] = max(wip, wip_limits[m])
