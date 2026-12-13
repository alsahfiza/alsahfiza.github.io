# Run from the repository root with Ruby and ImageMagick 7 before committing new projects.
require "date"
require "yaml"
require "digest"
require "fileutils"
require "uri"
out = "assets/img/cards"
FileUtils.mkdir_p(out)
cards = {}
previews = {}
sizes = {}
Dir.glob("{_posts,_powerbi,_tableau}/*.{md,html,markdown}").sort.each do |file|
  header = File.read(file).split(/^---\s*$/, 3)[1]
  image = YAML.safe_load(header, permitted_classes: [Date, Time], aliases: true)["image"]
  image = image["path"] if image.is_a?(Hash)
  next if !image || image.include?("ExcelValidationTool_2.webp")
  src = URI::DEFAULT_PARSER.unescape(image).sub(%r{^/}, "")
  abort "Missing file: #{src}" unless File.file?(src)
  id = Digest::SHA256.file(src).hexdigest[0,12]
  sizes[image] = IO.popen(["magick","identify","-format","%w %h",src], &:read).split.map(&:to_i)
  width = sizes[image].first
  candidates = [480,840].map { |n| [width,n].min }.uniq.map do |w|
    dest = "#{out}/#{id}-#{w}.webp"
    system("magick",src,"-resize","#{w}x>","-strip","-quality","84",dest,exception:true)
    if File.size(dest) >= File.size(src)
      File.delete(dest)
      [width, image]
    else
      [w,"/"+dest]
    end
  end
  if width > 840 && !candidates.include?([width,image])
    w = [width,1200].min
    dest = "#{out}/#{id}-preview-#{w}.webp"
    system("magick",src,"-resize","#{w}x>","-strip","-quality","90",dest,exception:true)
    if File.size(dest) < File.size(src)
      previews[image] = [w,"/"+dest]
    else
      File.delete(dest)
      previews[image] = [width,image]
    end
  end
  cards[image] = candidates.sort.to_h unless candidates.all? { |_,v| v == image }
end
File.write("_data/thumbnails.yml",cards.sort.to_h.to_yaml)
File.write("_data/card_sizes.yml",sizes.sort.to_h.to_yaml)
File.write("_data/project_previews.yml",previews.sort.to_h.to_yaml)
