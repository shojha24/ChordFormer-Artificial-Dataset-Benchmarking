from confor_head16 import ChordNet,chord_limit,ChordNetCNN
from mir.nn.train import NetworkInterface
from mir.nn.data_storage import FramedH5DataStorage
import mir.io as io
import new_datasets
from extractors.cqt import CQTV2,SimpleChordToID
from mir import io,DataEntry
from io_new.chordlab_io import ChordLabIO
from extractors.xhmm_ismir import XHMMDecoder
from complex_chord import Chord,ChordTypeLimit,shift_complex_chord_array_list,complex_chord_chop,enum_to_dict,\
    TriadTypes,SeventhTypes,NinthTypes,EleventhTypes,ThirteenthTypes,create_tag_list
from mir.music_base import NUM_TO_ABS_SCALE
from extractors.complex_chord_preprocess import chordlab_to_complex_chord
from mir import cache
import os
import numpy as np
from joblib import Parallel,delayed
from train_eval_test_split import get_test_fold_by_name
from mir.cache import mkdir_for_file
from mir.extractors.misc import FrameCount
from settings import DEFAULT_SR,DEFAULT_HOP_LENGTH
from mir.data_file import TextureBuilder

def visualize_dataset(net,dataset,chord_dict_name='ismir2017',music='music'):
    hmm=XHMMDecoder(template_file='data/%s_chord_list.txt'%chord_dict_name)
    dataset.append_extractor(CQTV2,'cqt',source=music)
    for entry in dataset.entries:
        print('lstm working on',entry.name)
        probs=net.inference(entry.cqt)
        chordlab=hmm.decode_to_chordlab(entry,probs,False)
        prob_vis=np.concatenate(probs,axis=1)
        entry.append_data(prob_vis,io.SpectrogramIO,'prob')
        entry.append_data(chordlab,ChordLabIO,'hmm_chord')
        entry.visualize(['prob','hmm_chord'],music=music)

def visualize_any(net,file,chord_dict_name='ismir2017'):
    hmm=XHMMDecoder(template_file='data/%s_chord_list.txt'%chord_dict_name)
    entry=DataEntry()
    entry.prop.set('sr',DEFAULT_SR)
    entry.prop.set('hop_length',DEFAULT_HOP_LENGTH)
    entry.append_file(file,io.MusicIO,'music')
    entry.append_extractor(CQTV2,'cqt')
    print('lstm working on',file)
    probs=net.inference(entry.cqt)
    chordlab=hmm.decode_to_chordlab(entry,probs,False)
    prob_vis=np.concatenate(probs,axis=1)
    entry.append_data(prob_vis,io.SpectrogramIO,'prob')
    entry.append_data(chordlab,ChordLabIO,'hmm_chord')
    #exporter=SonicVisualizerExporter()
    #exporter.create('temp/output.svl',sr=entry.prop.sr,win_shift=entry.prop.hop_length)
    #SimplerTexture().generate(entry.hmm_chord,None,exporter)
    #exporter.close()
    entry.visualize(['prob','hmm_chord'])

def _decode_and_save_worker(hmm, entry, probs, save_name, show, tag_list):
    chordlab = hmm.decode_to_chordlab(entry, probs, False)
    if show:
        prob_vis = np.concatenate(probs, axis=1)
        entry.append_data((tag_list, prob_vis), io.SpectrogramIO, 'prob')
        entry.append_data(chordlab, ChordLabIO, 'hmm_chord')
        entry.visualize(['prob', 'hmm_chord'])
    entry.append_data(chordlab, ChordLabIO, 'hmm_chord')
    entry.save('hmm_chord', save_name, True)
    entry.free()
    return entry.name

def eval_jam(cross_net_name, chord_dict_name='ismir2017', show=False, use_bass=True, use_7=True, use_extended=True, n_jobs=12):
    if '%d' in cross_net_name:
        nets = [NetworkInterface(ChordNet(None), cross_net_name % i, load_checkpoint=True) for i in range(5)]
    else:
        single_net = NetworkInterface(ChordNet(None), cross_net_name, load_checkpoint=True)
        nets = [single_net] * 5
    jam = new_datasets.create_jam_dataset()
    jam.append_extractor(CQTV2, 'cqt')
    jam.append_extractor(FrameCount, 'n_frame', source='cqt')
    tag_list = create_tag_list(chord_limit)
    hmm = XHMMDecoder(template_file='data/%s_chord_list.txt' % chord_dict_name, use_bass=use_bass, use_7=use_7, use_extended=use_extended)

    # Use pre-extracted H5 storage (1217 precomputed CQTs) when available to avoid redundant on-the-fly CQT re-extraction
    storage_x = None
    name_to_id = {}
    if os.path.exists('data/all_1217.csv') and os.path.exists('dataset/jams_cqt.h5d'):
        try:
            with open('data/all_1217.csv', 'r') as f_csv:
                song_names = [line.strip() for line in f_csv.readlines()]
            name_to_id = {name: i for i, name in enumerate(song_names)}
            storage_x = FramedH5DataStorage('jams_cqt')
            storage_x.load_meta()
            storage_x.load()
            print("Loaded precomputed CQTs directly from dataset/jams_cqt.h5d (instant loading).")
        except Exception as e:
            print(f"Warning: Could not open dataset/jams_cqt.h5d ({e}), falling back to on-the-fly CQT.")
            storage_x = None

    pending_entries = []
    for entry in jam.entries:
        save_name = 'output/output_%s_hmm_%s/%s.lab' % (cross_net_name, chord_dict_name, entry.name)
        actual_jam_path = 'output/output_%s_hmm_%s/jam/%s.lab' % (cross_net_name, chord_dict_name, entry.name)
        if os.path.exists(save_name) or os.path.exists(actual_jam_path):
            continue
        pending_entries.append((entry, save_name))

    total = len(jam.entries)
    remaining = len(pending_entries)
    print(f"Total songs: {total} | Already decoded: {total - remaining} | Remaining to decode: {remaining} (n_jobs={n_jobs})")
    if remaining == 0:
        print("All songs already decoded.")
        return

    def _task_generator():
        for i, (entry, save_name) in enumerate(pending_entries):
            fold_id = get_test_fold_by_name(entry.name)
            keyword = entry.name.replace('jam/', '')
            if storage_x is not None and keyword in name_to_id:
                song_id = name_to_id[keyword]
                song_len = storage_x.length[song_id]
                cqt = storage_x.locate(song_id, 0, song_len)
            else:
                cqt = entry.cqt
            probs = nets[fold_id].inference(cqt)
            entry.free()
            if (i + 1) % 50 == 0 or (i + 1) == remaining:
                print(f"[GPU] Inference queued: {i + 1}/{remaining} tracks...")
            yield hmm, entry, probs, save_name, show, tag_list

    Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_decode_and_save_worker)(*task) for task in _task_generator()
    )
    print(f"Finished parallel decoding for all {total} tracks.")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Decode multi-head chord predictions via HMM')
    parser.add_argument('model_pattern', nargs='?', default='chordformer_head16(1.0,1.0)_s%d.best', help='Model checkpoint pattern')
    parser.add_argument('dict_name', nargs='?', default='full', help='Chord dictionary name')
    parser.add_argument('--n_jobs', type=int, default=12, help='Number of parallel CPU worker jobs (default: 12)')
    args = parser.parse_args()

    eval_jam(args.model_pattern, chord_dict_name=args.dict_name, n_jobs=args.n_jobs)

