import React, { useRef, useEffect } from 'react';

interface WaveformVisualizerProps {
    data: Float32Array | null;
}

export const WaveformVisualizer: React.FC<WaveformVisualizerProps> = ({ data }) => {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);

    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas || !data) return;

        const ctx = canvas.getContext('2d');
        if (!ctx) return;

        const width = canvas.width;
        const height = canvas.height;

        // Clear background
        ctx.fillStyle = '#111';
        ctx.fillRect(0, 0, width, height);

        // Draw center line
        ctx.strokeStyle = '#333';
        ctx.beginPath();
        ctx.moveTo(0, height / 2);
        ctx.lineTo(width, height / 2);
        ctx.stroke();

        // Draw waveform
        ctx.lineWidth = 2;
        ctx.strokeStyle = '#4CAF50';
        ctx.beginPath();

        const sliceWidth = width / data.length;
        let x = 0;

        for (let i = 0; i < data.length; i++) {
            const v = data[i];
            const y = (v * (height / 2)) + (height / 2);

            if (i === 0) {
                ctx.moveTo(x, y);
            } else {
                ctx.lineTo(x, y);
            }

            x += sliceWidth;
        }

        ctx.stroke();
    }, [data]);

    return (
        <div style={{ margin: '2rem auto', maxWidth: '800px', background: '#000', borderRadius: '8px', overflow: 'hidden', border: '1px solid #333' }}>
            <canvas
                ref={canvasRef}
                width={800}
                height={200}
                style={{ display: 'block', width: '100%' }}
            />
        </div>
    );
};
