import { useEffect, useState } from 'react';
import { ImageOff } from 'lucide-react';
import { fetchAuthorizedThumbnailBlobUrl } from '../../services/imageDatasetService';

export default function AuthorizedImage({
  src,
  alt = 'Dataset image',
  className = 'h-full w-full object-cover',
  fallbackClassName = 'flex h-full w-full items-center justify-center bg-slate-100 text-slate-400',
}) {
  const [blobUrl, setBlobUrl] = useState(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let active = true;
    let currentUrl = null;
    setFailed(false);
    setBlobUrl(null);

    if (!src) {
      setFailed(true);
      return undefined;
    }

    fetchAuthorizedThumbnailBlobUrl(src)
      .then((url) => {
        if (!active) {
          if (url) window.URL.revokeObjectURL(url);
          return;
        }
        currentUrl = url;
        setBlobUrl(url);
      })
      .catch(() => {
        if (active) setFailed(true);
      });

    return () => {
      active = false;
      if (currentUrl) window.URL.revokeObjectURL(currentUrl);
    };
  }, [src]);

  if (failed || !blobUrl) {
    return (
      <div className={fallbackClassName}>
        <ImageOff className="h-5 w-5" />
      </div>
    );
  }

  return <img src={blobUrl} alt={alt} className={className} />;
}
