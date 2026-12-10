require "shellwords"
gem "yadisk", "0.3.0"
require "yadisk/main"

class DatasetDownload < Yadisk::Main
  def initialize(destination)
    @destination = destination
  end

  private

  def esc(value)
    Shellwords.escape(value)
  end

  def system(command)
    url = Shellwords.split(command).fetch(1)
    super("wget", "--quiet", "--output-document", @destination, "--", url)
  end
end

public_url, destination = ARGV
exit DatasetDownload.new(destination).download(public_url)
