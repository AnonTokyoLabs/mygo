package render

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
)

// ffmpegSink pipes the frames to ffmpeg, as raw BGRA or NV12, and the sound
// track from a file it reads as a second input. A background writer goroutine
// with a small ring of reusable frame buffers decouples GPU rendering from
// blocking pipe writes.
type ffmpegSink struct {
	spec       videoSpec
	cmd        *exec.Cmd
	in         io.WriteCloser
	w          *bufio.Writer
	errs       bytes.Buffer
	sound      string // the file of the sound track, "" for none
	freeCh     chan []byte
	writeCh    chan []byte
	stopCh     chan struct{}
	writerDone chan struct{}
	writeErr   error
	closed     bool
	aborted    bool
}

const ffmpegRingSlots = 4

func newFFmpegSink(ctx context.Context, spec videoSpec) (_ sink, err error) {
	bin := spec.ffmpeg
	if bin == "" {
		bin = "ffmpeg"
	}
	path, err := exec.LookPath(bin)
	if err != nil {
		return nil, fmt.Errorf("render: no ffmpeg: %w", err)
	}
	s := &ffmpegSink{spec: spec}
	defer func() {
		if err != nil {
			s.abort()
		}
	}()
	inFmt := "bgra"
	args := []string{"-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "rawvideo"}
	if spec.nv12 {
		inFmt = "nv12"
		args = append(args, "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709")
	}
	args = append(args, "-pix_fmt", inFmt, "-s", fmt.Sprintf("%dx%d", spec.w, spec.h),
		"-framerate", fmt.Sprintf("%d/%d", spec.num, spec.den), "-i", "pipe:0")
	if spec.sound != nil {
		if s.sound, err = writeRaw(filepath.Dir(spec.path), spec.sound); err != nil {
			return nil, err
		}
		args = append(args, "-f", "s16le", "-ar", strconv.Itoa(sampleRate), "-ac", "2", "-i", s.sound,
			"-map", "0:v", "-map", "1:a")
		if spec.container == webm {
			args = append(args, "-c:a", "libopus")
		} else {
			args = append(args, "-c:a", "aac")
		}
		args = append(args, "-b:a", strconv.Itoa(spec.audioBitrate))
	}
	args = append(args, s.videoArgs()...)
	args = append(args, "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", spec.path)
	// -nostdin keeps ffmpeg from reading keys; the frames come on its
	// standard input all the same, as pipe:0.
	s.cmd = exec.CommandContext(ctx, path, args...)
	s.cmd.Stderr = &s.errs
	if s.in, err = s.cmd.StdinPipe(); err != nil {
		return nil, err
	}
	if err := s.cmd.Start(); err != nil {
		return nil, fmt.Errorf("render: ffmpeg: %w", err)
	}
	s.w = bufio.NewWriterSize(s.in, 1<<20)
	s.freeCh = make(chan []byte, ffmpegRingSlots)
	for range ffmpegRingSlots {
		s.freeCh <- nil
	}
	s.writeCh = make(chan []byte, ffmpegRingSlots)
	s.stopCh = make(chan struct{})
	s.writerDone = make(chan struct{})
	go s.runWriter()
	return s, nil
}

func (s *ffmpegSink) runWriter() {
	defer close(s.writerDone)
	var writeErr error
loop:
	for {
		select {
		case <-s.stopCh:
			break loop
		case buf, ok := <-s.writeCh:
			if !ok {
				break loop
			}
			if writeErr == nil {
				if _, err := s.w.Write(buf); err != nil {
					writeErr = err
				}
			}
			s.freeCh <- buf
			if writeErr != nil {
				break loop
			}
		}
	}
	if writeErr == nil {
		select {
		case <-s.stopCh:
		default:
			writeErr = s.w.Flush()
		}
	}
	_ = s.in.Close()
	waitErr := s.cmd.Wait()
	if writeErr != nil {
		s.writeErr = writeErr
	} else if waitErr != nil {
		s.writeErr = waitErr
	}
}

// writeRaw writes the sound track into a file of its own in dir.
func writeRaw(dir string, track []int16) (string, error) {
	f, err := os.CreateTemp(dir, ".render-sound-*.raw")
	if err != nil {
		return "", err
	}
	w := bufio.NewWriterSize(f, 1<<16)
	err = binary.Write(w, binary.LittleEndian, track)
	if err == nil {
		err = w.Flush()
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		os.Remove(f.Name())
		return "", err
	}
	return f.Name(), nil
}

// videoArgs returns ffmpeg's arguments for the codec: a bitrate if one
// was asked for, else a constant quality, as x264's CRF 18.
func (s *ffmpegSink) videoArgs() []string {
	sp := s.spec
	rate := func(crf string) []string {
		if sp.bitrate > 0 {
			return []string{"-b:v", strconv.Itoa(sp.bitrate)}
		}
		return []string{"-crf", crf}
	}
	var a []string
	switch sp.codec {
	case H264:
		a = append([]string{"-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p"}, rate("18")...)
	case HEVC:
		a = append([]string{"-c:v", "libx265", "-preset", "medium", "-pix_fmt", "yuv420p", "-tag:v", "hvc1"}, rate("22")...)
	case ProRes:
		a = []string{"-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"}
	case ProRes4444:
		pf := "yuv444p10le"
		if sp.alpha {
			pf = "yuva444p10le"
		}
		a = []string{"-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", pf}
	case VP9:
		pf := "yuv420p"
		if sp.alpha {
			pf = "yuva420p"
		}
		a = []string{"-c:v", "libvpx-vp9", "-pix_fmt", pf, "-row-mt", "1"}
		if sp.bitrate > 0 {
			a = append(a, "-b:v", strconv.Itoa(sp.bitrate))
		} else {
			a = append(a, "-crf", "31", "-b:v", "0")
		}
	}
	if sp.container == mp4 {
		a = append(a, "-movflags", "+faststart")
	}
	return a
}

func (s *ffmpegSink) frame(_ int, pix []byte) error {
	var dst []byte
	select {
	case dst = <-s.freeCh:
	case <-s.writerDone:
		return s.formatErr(s.writeErr)
	}
	if cap(dst) < len(pix) {
		dst = make([]byte, len(pix))
	} else {
		dst = dst[:len(pix)]
	}
	if s.spec.alpha {
		// ffmpeg's BGRA is straight.
		unpremultiplyBGRA(dst, pix)
	} else {
		copy(dst, pix)
	}
	select {
	case s.writeCh <- dst:
		return nil
	case <-s.writerDone:
		return s.formatErr(s.writeErr)
	}
}

// unpremultiplyBGRA copies premultiplied BGRA pixels into straight ones.
func unpremultiplyBGRA(dst, src []byte) {
	unpremultiply(dst, src)
	// unpremultiply swapped red and blue, for RGBA: swap them back.
	for i := 0; i+3 < len(dst); i += 4 {
		dst[i], dst[i+2] = dst[i+2], dst[i]
	}
}

// formatErr returns what ffmpeg said once it stopped, after err.
func (s *ffmpegSink) formatErr(err error) error {
	if msg := strings.TrimSpace(s.errs.String()); msg != "" {
		return errors.New("render: ffmpeg: " + msg)
	}
	if err == nil {
		return errors.New("render: ffmpeg: writer stopped unexpectedly")
	}
	return fmt.Errorf("render: ffmpeg: %w", err)
}

func (s *ffmpegSink) close() error {
	defer s.removeSound()
	if !s.closed {
		s.closed = true
		close(s.writeCh)
	}
	<-s.writerDone
	if s.writeErr != nil {
		return s.formatErr(s.writeErr)
	}
	return nil
}

func (s *ffmpegSink) removeSound() {
	if s.sound != "" {
		os.Remove(s.sound)
		s.sound = ""
	}
}

func (s *ffmpegSink) abort() {
	if s.writerDone != nil {
		if !s.aborted {
			s.aborted = true
			close(s.stopCh)
			if s.cmd != nil && s.cmd.Process != nil {
				_ = s.cmd.Process.Kill()
			}
		}
		<-s.writerDone
	} else {
		if s.in != nil {
			_ = s.in.Close()
		}
		if s.cmd != nil && s.cmd.Process != nil {
			_ = s.cmd.Process.Kill()
			_ = s.cmd.Wait()
		}
	}
	s.removeSound()
}
